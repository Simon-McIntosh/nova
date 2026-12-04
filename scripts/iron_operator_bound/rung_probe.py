"""Probe the energy witness' near pairs at the top ladder rung.

The graded 16/80 WEST operator, assembled under the span-scaled near-pair rule,
still exceeds the demagnetisation energy bound by 8.96e-8.  Its witness'
numerator is concentrated on eight cells, and the leading carrier's near pairs
are published at rung 128.  This script recomputes every near-pair entry that
touches those cells at a chosen rung, patches the affected block through the
assembler's own kernels, and certifies the patched copy with the same
shift-bisection certificate the published operator was measured with.

Three arms run through the one patch path:

``control``
    the published per-pair rule, which must reproduce the published entries to
    rounding and the published excess to its certificate.  This is the positive
    control: a patch path that cannot rebuild what is already published says
    nothing about a new rung.
``rung128``
    every witness pair at a constant 128 nodes, against the control.
``rung256``
    every witness pair at the top ladder rung.

Only the affected block is rebuilt.  The mutual, the edge-against-volume
moments and the volume potential are all pairwise kernels, so evaluating them
over the affected cells and their incident atoms returns exactly the entries
the full assembly put there; the block is then patched into an in-memory copy
of the published operator.  The published operator and every receipt under the
evidence root are read-only, and no patched operator is ever written.

    python scripts/iron_operator_bound/rung_probe.py --output <run-dir>

One receipt per arm lands as soon as that arm completes, so an allocation that
expires part-way loses one certificate rather than the run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from scripts.iron_operator_bound import block_quotient as certificate  # noqa: E402
from scripts.iron_operator_bound import persisted as instrument  # noqa: E402

assert jax.config.jax_enable_x64

LABEL = "graded-16-80"
EVIDENCE = Path("/work/projects/imas_gpu/nova/evidence/iron-core-magnetisation")
OPERATOR = (
    EVIDENCE / "linear-magnetisation/west-h200/graded-16-80-span-rule-operator.npy"
)
LOCALISE = (
    EVIDENCE
    / "operator-bound-graded/reassembly-span-rule/new/localise-graded-16-80.json"
)
ORDER = 24
PAD = 1024
ARMS = ("control", "rung128", "rung256")
ARM_NODES = {"rung128": 128.0, "rung256": 256.0}


def incidence(geometry, count):
    """Return atom-to-cell and cell-to-atom incidence from the edge coefficient.

    ``edge_coefficient`` maps (component, cell, basis) rows onto (atom, affine
    power) columns, so a column's atom and a row's cell give the incidence
    directly.  Both directions are needed: an atom's cells decide which cells a
    changed pair propagates into, and a cell's atoms decide which mutual entries
    and moments its block reads.
    """
    coefficient = geometry["edge_coefficient"].tocoo()
    atoms = coefficient.col // 2
    cells = (coefficient.row // 3) % count
    pairs = np.unique(np.column_stack((atoms, cells)), axis=0)
    atom_cells = {}
    for atom, cell in pairs:
        atom_cells.setdefault(int(atom), []).append(int(cell))
    cell_atoms = {}
    for atom, cell in pairs:
        cell_atoms.setdefault(int(cell), []).append(int(atom))
    return atom_cells, cell_atoms


def witness_selection(geometry, witness):
    """Return the pairs, atoms and cells a patch on ``witness`` must rebuild.

    A changed pair moves the energy of every cell whose edge coefficient
    carries either atom, so the affected cells are the closure over the atoms
    the witness pairs touch, and the affected atoms are everything those cells
    read.  Both sets are taken to a fixed point: the cells fix the atoms and
    the atoms fix the cells, and a single pass in that order is the closure
    because incidence is finite.
    """
    from nova.biot import tiledassembly as tiled

    count = len(geometry["gram"])
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)
    lengths = np.linalg.norm(atoms[:, 1] - atoms[:, 0], axis=1)
    centres = atoms.mean(axis=1)
    atom_cells, cell_atoms = incidence(geometry, count)
    touched = sorted({int(atom) for cell in witness for atom in cell_atoms[int(cell)]})
    first, second = instrument.near_pairs(
        atoms, lengths, centres, np.asarray(touched), orderings=True
    )
    seed = np.unique(np.concatenate((first, second)))
    cells = sorted({cell for atom in seed for cell in atom_cells[int(atom)]})
    cells = np.asarray(sorted(set(cells) | {int(cell) for cell in witness}))
    affected = sorted({atom for cell in cells for atom in cell_atoms[int(cell)]})
    affected = np.asarray(affected)
    local = np.full(len(atoms), -1, dtype=np.int64)
    local[affected] = np.arange(len(affected))
    separation = tiled._segment_separation(
        atoms[first, 0], atoms[first, 1], atoms[second, 0], atoms[second, 1]
    )
    return dict(
        first=local[first],
        second=local[second],
        atoms=affected,
        cells=cells,
        lengths=lengths,
        span=np.maximum(lengths[first], lengths[second]),
        separation=separation,
        touched=np.asarray(touched),
    )


def pair_nodes(selection, arm):
    """Return the node count each selected pair is integrated at under ``arm``."""
    if arm in ARM_NODES:
        return np.full(len(selection["first"]), ARM_NODES[arm])
    return tiled_nodes(selection)


def tiled_nodes(selection):
    """Return the published per-pair rung of every selected pair."""
    from nova.biot import tiledassembly as tiled

    return tiled._near_edge_nodes(ORDER, selection["span"], selection["separation"])


CLASSES = ("self", "adjacent", "near", "far")
SELF, ADJACENT, NEAR, FAR = range(4)
TRANSFORM = np.array([[1.0, 1.0], [0.0, -1.0]])


def pair_geometry(atoms, first, second):
    """Return each pair's kind, orientation flips and own-rung node count.

    This reads ``tiledassembly._linear_edge_mutual``'s classification and
    orientation: a coincident pair is ``self``, a pair sharing an endpoint is
    ``adjacent`` and is re-oriented so the shared point leads, a pair inside
    three summed lengths is ``near`` at its span-rule rung, and the rest are
    ``far`` at eight nodes.  Reproducing the orientation is what lets a
    recomputed pair be compared with the published entry at all.
    """
    from nova.biot import tiledassembly as tiled

    a, b = atoms[first, 0].copy(), atoms[first, 1].copy()
    c, d = atoms[second, 0].copy(), atoms[second, 1].copy()
    same = first == second
    adjacent = np.zeros(len(first), dtype=bool)
    flip_left = np.zeros(len(first), dtype=bool)
    flip_right = np.zeros(len(first), dtype=bool)
    for left, right in ((0, 1), (1, 0), (1, 1)):
        shared = np.all(atoms[first, left] == atoms[second, right], axis=1) & ~same
        adjacent |= shared
        flip_left |= shared & bool(left)
        flip_right |= shared & bool(right)
    a[flip_left], b[flip_left] = b[flip_left].copy(), a[flip_left].copy()
    c[flip_right], d[flip_right] = d[flip_right].copy(), c[flip_right].copy()
    lengths = np.linalg.norm(atoms[:, 1] - atoms[:, 0], axis=1)
    centres = atoms.mean(axis=1)
    near = np.linalg.norm(centres[first] - centres[second], axis=1) < 3 * (
        lengths[first] + lengths[second]
    )
    regular = near & ~same & ~adjacent
    kind = np.full(len(first), FAR, dtype=np.int8)
    kind[same] = SELF
    kind[adjacent] = ADJACENT
    kind[regular] = NEAR
    ladder = tiled._near_edge_nodes(
        ORDER,
        np.maximum(lengths[first], lengths[second]),
        tiled._segment_separation(a, b, c, d),
    )
    nodes = np.full(len(first), 0, dtype=np.int64)
    nodes[kind == SELF] = ORDER
    nodes[kind == ADJACENT] = ORDER
    nodes[kind == NEAR] = ladder[kind == NEAR]
    nodes[kind == FAR] = 8
    return dict(
        a=a,
        b=b,
        c=c,
        d=d,
        kind=kind,
        nodes=nodes,
        flip_left=flip_left,
        flip_right=flip_right,
        scale=lengths[first] * lengths[second],
    )


def pair_blocks(atoms, first, second, level=None, nodes=None):
    """Return the ``(2, 2)`` mutual block of every pair at its node count.

    ``level`` names the node count of each kind; a ``None`` entry keeps the
    pair's own span-rule rung.  ``nodes`` overrides the node count of every
    pair directly, which is what :func:`rewrite_pairs` passes; it wins over
    ``level``.  The kind sets the evaluator family, so self and adjacent pairs
    take their own, and the rest are the smooth ``regular`` family.
    """
    from nova.biot import tiledassembly as tiled

    geometry = pair_geometry(atoms, first, second)
    kind = geometry["kind"]
    if nodes is None:
        chosen = geometry["nodes"].copy()
    else:
        chosen = np.asarray(nodes, dtype=np.int64).copy()
    for index, name in enumerate(CLASSES):
        if nodes is not None:
            break
        if level is not None and level.get(name) is not None:
            chosen[kind == index] = int(level[name])
    families = {SELF: "self", ADJACENT: "adjacent", NEAR: "regular", FAR: "regular"}
    blocks = np.empty((len(first), 2, 2))
    for index in range(4):
        for value in np.unique(chosen[kind == index]):
            selected = np.flatnonzero((kind == index) & (chosen == value))
            evaluator = tiled._mutual_edge_evaluator(int(value), families[index], True)
            for offset in range(0, len(selected), PAD):
                batch = selected[offset : offset + PAD]
                padded = np.pad(batch, (0, PAD - len(batch)), mode="edge")
                entry = np.array(
                    evaluator(
                        geometry["a"][padded],
                        geometry["b"][padded],
                        geometry["c"][padded],
                        geometry["d"][padded],
                    )
                )[: len(batch)]
                entry[geometry["flip_left"][batch]] = (
                    TRANSFORM.T @ entry[geometry["flip_left"][batch]]
                )
                entry[geometry["flip_right"][batch]] = (
                    entry[geometry["flip_right"][batch]] @ TRANSFORM
                )
                entry *= geometry["scale"][batch][:, None, None]
                blocks[batch] = entry
    return blocks


def rewrite_pairs(mutual, atoms, lengths, first, second, nodes):
    """Overwrite selected regular near pairs' mutual blocks at ``nodes``.

    ``mutual`` is the owner's edge mutual over the affected atoms, and the
    blocks written here are :func:`pair_blocks`' evaluation at each pair's own
    node count, so a pair rewritten at its own rung reproduces the owner's
    entry and a
    pair rewritten at a new rung is exactly what the owner would produce with
    the rule changed.
    """
    blocks = pair_blocks(atoms, first, second, nodes=nodes)
    written = mutual.reshape(len(atoms), 2, len(atoms), 2)
    written[first, :, second, :] = blocks
    written[second, :, first, :] = blocks.transpose(0, 2, 1)
    return mutual


def edge_mutual(atoms):
    """Return the owner's edge mutual over the affected atoms."""
    from nova.biot import tiledassembly as tiled

    return tiled._linear_edge_mutual(
        np.asarray(atoms, dtype=np.float64), iron._PLAN, ORDER
    )


def operator_rows(count, cells):
    """Return the operator row indices of ``cells`` in assembly order."""
    return np.concatenate(
        [
            3 * component * count + 3 * np.asarray(cells)[:, None] + np.arange(3)
            for component in range(2)
        ]
    ).reshape(-1)


def atom_columns(atoms):
    """Return the mutual column indices of ``atoms`` in assembly order."""
    return np.column_stack((2 * np.asarray(atoms), 2 * np.asarray(atoms) + 1)).reshape(
        -1
    )


def fixed_blocks(polygons, geometry, cells, atoms):
    """Return the rule-independent cross and volume terms of the affected block.

    The affine-edge against uniform-volume moments and the volume potential are
    pairwise kernels, so they are evaluated once over the affected cells and
    their incident atoms and added to every arm's edge block unchanged.
    """
    from nova.biot import tiledassembly as tiled

    count = len(polygons)
    plan = iron._PLAN
    edge = geometry["edge_coefficient"].tocsr()
    volume = geometry["volume_coefficient"].tocsr()
    selected = [polygons[int(index)] for index in cells]
    packed = tiled._polygon_current_geometry(selected)
    positions = np.asarray(atoms)
    points_atoms = np.asarray(geometry["atoms"], dtype=np.float64)[positions]
    boundary_order = max(6, ORDER // 2)
    nodes, weights = np.polynomial.legendre.leggauss(boundary_order)
    parameter, weights = (nodes + 1) / 2, weights / 2
    edge_volume = np.empty((2 * len(positions), len(selected)))
    for begin in range(0, len(positions), 256):
        block = points_atoms[begin : begin + 256]
        points = block[:, :1] + parameter[None, :, None] * (block[:, 1:] - block[:, :1])
        flux = tiled._polygon_current_response(
            selected, points.reshape(-1, 2), plan, packed=packed, flux_only=True
        )[0]
        flux = flux.reshape(len(block), boundary_order, len(selected))
        moments = np.einsum(
            "eqc,q,qp,e->epc",
            flux,
            weights,
            np.column_stack((np.ones(boundary_order), parameter)),
            np.linalg.norm(block[:, 1] - block[:, 0], axis=1),
        )
        edge_volume[2 * begin : 2 * (begin + len(block))] = moments.reshape(
            -1, len(selected)
        )
    volume_block = tiled.volume_mutual(
        selected,
        plan,
        packed=packed,
        section_order=tiled._volume_section_order(ORDER),
        refine_order=tiled._volume_near_section_order(ORDER),
    )
    rows = operator_rows(count, cells)
    columns = atom_columns(positions)
    values = volume[rows][:, np.asarray(cells)]
    cross = np.asarray((edge[rows][:, columns] @ edge_volume) @ values.T)
    potential = np.asarray((values @ volume_block) @ values.T)
    return dict(
        rows=rows,
        columns=columns,
        cells=np.asarray(cells),
        cross=cross,
        potential=potential,
        values=values,
        properties=dict(
            atoms=int(len(positions)),
            cells=int(len(cells)),
            volume_block_bytes=int(volume_block.nbytes),
        ),
    )


def block_operator(geometry, mutual, fixed):
    """Return the affected cells' operator block from a mutual and fixed terms."""
    edge = geometry["edge_coefficient"].tocsr()
    gram = geometry["gram"][fixed["cells"]]
    rows = fixed["rows"]
    edges = edge[rows][:, fixed["columns"]]
    energy = np.asarray((edges @ mutual) @ edges.T)
    energy += fixed["cross"]
    energy += fixed["cross"].T
    energy += fixed["potential"]
    energy = (energy + energy.T) / 2
    inverse = np.tile(np.linalg.inv(gram), (2, 1, 1))
    operator = np.einsum(
        "cij,cjk->cik", inverse, energy.reshape(2 * len(fixed["cells"]), 3, -1)
    )
    return operator.reshape(6 * len(fixed["cells"]), -1)


def arm_block(geometry, selection, fixed, arm):
    """Return one arm's affected-cell operator block."""
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)[selection["atoms"]]
    mutual = edge_mutual(atoms)
    if arm != "control":
        rewrite_pairs(
            mutual,
            atoms,
            selection["lengths"][selection["atoms"]],
            selection["first"],
            selection["second"],
            pair_nodes(selection, arm),
        )
    return block_operator(geometry, mutual, fixed)


def block_difference(left, right):
    """Return the entry differences of two blocks, at several scales.

    ``block_relative`` is the largest difference against the block's own largest
    entry, which is the scale a perturbation of this block is read against: a
    per-entry ratio is not defined at all fractional entries, and on the
    assembled operator a single entry near zero drives that ratio to any size
    while the block agrees to the last bit.  ``relative_entry`` keeps that
    strict per-entry maximum over the entries that carry the block's own
    magnitude.  ``frobenius_relative`` and ``median_abs`` describe the whole
    matrix rather than its worst entry, and the per-threshold maxima say how
    far the entries that carry the block's magnitude moved, so a change
    confined to rounding-sized entries is distinguishable from one that moves
    the entries a reader sees.
    """
    difference = np.abs(
        np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    )
    published = np.abs(np.asarray(right, dtype=np.float64))
    magnitude = float(published.max())
    column = dict(
        max_abs=float(difference.max()),
        block_relative=float(difference.max() / magnitude) if magnitude else None,
        frobenius=float(np.linalg.norm(difference)),
        frobenius_relative=float(
            np.linalg.norm(difference) / np.linalg.norm(published)
        ),
        median_abs=float(np.median(difference)),
        magnitude=magnitude,
        block_frobenius=float(np.linalg.norm(published)),
        entries_changed=int(np.count_nonzero(difference)),
        entries_total=int(published.size),
    )
    for label, threshold in (("1e-2", 1.0e-2), ("1e-3", 1.0e-3), ("1e-4", 1.0e-4)):
        carried = published > threshold * magnitude
        column[f"max_relative_over_{label}_max"] = (
            float((difference[carried] / published[carried]).max())
            if carried.any()
            else None
        )
        column[f"entries_over_{label}_max"] = int(np.count_nonzero(carried))
    carried = published > 1.0e-9 * magnitude
    column["relative_entry"] = (
        float((difference[carried] / published[carried]).max())
        if carried.any()
        else None
    )
    return column


def patched(operator, rows, block):
    """Return a copy of ``operator`` with ``block`` placed at ``rows``."""
    patched_operator = np.array(operator, dtype=np.float64)
    patched_operator[np.ix_(rows, rows)] = block
    return patched_operator


def save_fixed(path, fixed):
    """Write the rule-independent block terms so a rerun skips the rebuild."""
    np.savez(
        path,
        rows=fixed["rows"],
        columns=fixed["columns"],
        cells=fixed["cells"],
        cross=fixed["cross"],
        potential=fixed["potential"],
        values=fixed["values"].toarray(),
    )


def load_fixed(path):
    """Read the cached rule-independent block terms."""
    from scipy import sparse

    with np.load(path) as cache:
        fixed = {name: cache[name] for name in ("rows", "columns", "cells")}
        fixed["cross"] = cache["cross"]
        fixed["potential"] = cache["potential"]
        fixed["values"] = sparse.csr_matrix(cache["values"])
    fixed["properties"] = dict(
        atoms=int(len(fixed["columns"]) // 2),
        cells=int(len(fixed["cells"])),
        volume_block_bytes=None,
        cached=True,
    )
    return fixed


def certify(operator, source, label, *, iterations, seed, bisections, shift_high):
    """Certify one in-memory operator and return its receipt row."""
    staged = instrument.stage(dict(source, matrix=operator))
    del operator
    result = certificate.certify(
        staged,
        iterations=iterations,
        seed=seed,
        label=label,
        shift_high=shift_high,
        bisections=bisections,
    )
    row = {
        key: result.get(key)
        for key in (
            "method",
            "holds",
            "detail",
            "dimension",
            "lambda_min",
            "lambda_min_residual",
            "shift",
            "shift_bracket",
            "roundoff_floor",
            "margin",
            "maximum",
            "rayleigh",
            "eigen_residual",
            "metric_quadratic",
            "iterations",
            "build_seconds",
            "cholesky_seconds",
            "seconds",
        )
    }
    row["label"] = label
    row["excess"] = None if row["maximum"] is None else row["maximum"] - 1.0
    return row, result.get("witness")


DEFAULT_CONTROL_TOLERANCE = 1.0e-10


def control_guard(control, tolerance, default_tolerance):
    """Return the admission record for one control block difference.

    The control arm rebuilds the published block through the patch path, so it
    is the path's check on itself: a new rung's reading is withheld when the
    control cannot reproduce the published entries.  ``block_relative`` is the
    largest entry difference measured against the block's own largest entry,
    which is the scale a perturbation of the block is read against.  A control
    whose difference is set by the published block's own rounding is admitted by
    raising the tolerance explicitly, and this record carries both figures, so
    the relaxation is a field of a committed receipt rather than a flag in the
    launcher that produced it.
    """
    relative = float(control["difference_vs_published"]["block_relative"])
    return dict(
        arm=control.get("arm"),
        source="block-control.json",
        block_relative=relative,
        tolerance=float(tolerance),
        default_tolerance=float(default_tolerance),
        would_refuse_at_default=bool(relative > default_tolerance),
        admitted=bool(relative <= tolerance),
        factor_over_default=float(relative / default_tolerance),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("probe", "guard"),
        default="probe",
        help="probe runs the arms and prints the readings; guard re-applies the "
        "control tolerance to an existing control receipt and writes the "
        "admission record beside it",
    )
    parser.add_argument("--operator", type=Path, default=OPERATOR)
    parser.add_argument("--localise", type=Path, default=LOCALISE)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument(
        "--blocks-only",
        action="store_true",
        help="build and compare the affected blocks without certifying",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="read cached block terms and arm blocks when they exist, so a "
        "rerun after a failure does not rebuild them",
    )
    parser.add_argument(
        "--certify",
        nargs="+",
        default=None,
        help="the arms to certify; the block arms are built for every --arms "
        "entry either way, and this drops a certificate a shorter deadline "
        "cannot carry",
    )
    parser.add_argument(
        "--bisections",
        type=int,
        default=8,
        help="shift-bisection steps before inverse iteration; each step costs "
        "one factorization, and the reading itself comes from the iteration",
    )
    parser.add_argument(
        "--shift-high",
        type=float,
        default=2.0e-12,
        help="first shift tried above the eigenvalue; a shift close to the "
        "smallest eigenvalue converges the inverse iteration in a few steps, "
        "and a shift far above it leaves the reading unconverged however many "
        "iterations are run",
    )
    parser.add_argument(
        "--control-tolerance",
        type=float,
        default=DEFAULT_CONTROL_TOLERANCE,
        help="largest difference between the control block and the published "
        "one, as a fraction of the block's own largest entry, before the patch "
        "path stops rather than certifying a block the published rule cannot "
        "rebuild",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.mode == "guard":
        control = json.loads((args.output / "block-control.json").read_text())
        record = control_guard(
            control,
            args.control_tolerance,
            DEFAULT_CONTROL_TOLERANCE,
        )
        instrument.write(args.output / "guard.json", record)
        print(json.dumps(record, default=float), flush=True)
        return

    began = time.monotonic()

    def report(row):
        print(json.dumps(row, default=float), flush=True)

    localise = json.loads(args.localise.read_text())
    witness = [int(entry["cell"]) for entry in localise["localisation"]["cells"]]
    from scripts.iron_graded_refinement.measure import west_inputs

    inputs = west_inputs()
    source = instrument.stage(instrument.load(LABEL, inputs, operator=args.operator))
    polygons = source["cells"].polygons
    geometry = source["geometry"]
    report(
        dict(
            stage="loaded",
            cells=int(source["count"]),
            unknowns=int(source["dimension"]),
            geometry_digest=source["geometry_digest"],
            operator_path=str(source["path"]),
            seconds=time.monotonic() - began,
        )
    )
    selection = witness_selection(geometry, witness)
    cache = args.output / "fixed-blocks.npz"
    if args.reuse and cache.exists():
        fixed = load_fixed(cache)
        print(f"# reused the cached block terms at {cache}", flush=True)
    else:
        fixed = fixed_blocks(polygons, geometry, selection["cells"], selection["atoms"])
        save_fixed(cache, fixed)
    rows = fixed["rows"]
    published_path = args.output / "published-block.npy"
    if args.reuse and published_path.exists():
        published = np.load(published_path)
    else:
        published = np.array(source["operator"][np.ix_(rows, rows)])
        np.save(published_path, published)
    report(
        dict(
            stage="selection",
            witness=witness,
            pairs=int(len(selection["first"])),
            atoms=int(len(selection["atoms"])),
            affected_cells=int(len(selection["cells"])),
            touched_atoms=int(len(selection["touched"])),
            published_rung_counts={
                str(int(value)): int(count)
                for value, count in zip(
                    *np.unique(tiled_nodes(selection), return_counts=True), strict=True
                )
            },
            fixed=fixed["properties"],
            seconds=time.monotonic() - began,
        )
    )

    blocks = {}
    for arm in args.arms:
        stamp = time.monotonic()
        block_path = args.output / f"block-{arm}-matrix.npy"
        if args.reuse and block_path.exists():
            blocks[arm] = np.load(block_path)
            row = dict(arm=arm, seconds=0.0, cached=True)
        else:
            blocks[arm] = arm_block(geometry, selection, fixed, arm)
            np.save(block_path, blocks[arm])
            row = dict(arm=arm, seconds=time.monotonic() - stamp)
        if arm != "control":
            row["difference_vs_published"] = block_difference(blocks[arm], published)
        instrument.write(args.output / f"block-{arm}.json", row)
        report(row)
    control_block = blocks.get("control")
    if control_block is None:
        control_path = args.output / "block-control-matrix.npy"
        if control_path.exists():
            control_block = np.load(control_path)
    control = (
        block_difference(control_block, published)
        if control_block is not None
        else None
    )
    if control is not None:
        instrument.write(
            args.output / "block-control.json",
            dict(arm="control", difference_vs_published=control),
        )
        report(dict(arm="control", difference_vs_published=control))
    if args.blocks_only:
        return
    if control is not None and control["block_relative"] > args.control_tolerance:
        print(
            "# the control arm does not rebuild the published block: the patch"
            " path is not exact here, so a new rung's reading is withheld",
            flush=True,
        )
        raise SystemExit(2)

    for arm in args.certify or args.arms:
        stamp = time.monotonic()
        row, witness_vector = certify(
            patched(source["operator"], rows, blocks[arm]),
            source,
            f"rung-probe-{arm}",
            iterations=args.iterations,
            seed=args.seed,
            bisections=args.bisections,
            shift_high=args.shift_high,
        )
        row["arm"] = arm
        row["seconds_arm"] = time.monotonic() - stamp
        if witness_vector is not None:
            np.save(args.output / f"certify-{arm}-witness.npy", witness_vector)
        instrument.write(args.output / f"certify-{arm}.json", row)
        report(row)
        del witness_vector


if __name__ == "__main__":
    main()
