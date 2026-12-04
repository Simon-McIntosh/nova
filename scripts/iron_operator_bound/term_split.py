"""Split the energy witness by interaction class and replace one class at a time.

The graded 16/80 WEST operator, assembled under the span-scaled near-pair rule,
sits above the demagnetisation energy bound by 8.96e-8, and the near-pair
quadrature has been shown to have converged.  This module separates the
certificate witness' quadratic form into four classes of cell pair and asks
which one carries a defect:

``self``
    a cell with itself, ``i = j``;
``adjacent``
    two cells sharing a vertex or an edge;
``near``
    a non-adjacent cell pair holding at least one regular-near atom pair, the
    pairs :func:`persisted.edge_atom_report` classifies;
``far``
    every remaining cell pair, which the assembler integrates at eight nodes.

The split is of the numerator ``w.T Q G w`` the certificate maximises, built
from ``Q G`` one cell-block row at a time so neither the metric-weighted
operator nor its product is materialised.  ``Q`` is block diagonal, so only the
``self`` class carries metric weight, and the four class excesses therefore sum
to the whole excess.

One class at a time is then replaced.  A class touching the witness cells has
every atom pair it spans re-integrated by an independent rule &mdash; a higher
order for the smooth and singular pairs, the top ladder rung for the required
near pairs &mdash; and the difference is applied to a copy of the published
operator, every other entry of which is left untouched.  The patched copy is
certified by the same shift-bisection certificate the published operator was
measured with.  A class whose replacement leaves the excess where it was is
cleared; the class whose replacement moves it is the defect.

    python scripts/iron_operator_bound/term_split.py --mode split \
        --output <run-dir>
    python scripts/iron_operator_bound/term_split.py --mode arm \
        --class far --output <run-dir>
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from nova.biot import tiledassembly as tiled  # noqa: E402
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
WITNESS = (
    EVIDENCE
    / "operator-bound-graded/reassembly-span-rule/new/certify-graded-16-80-witness.npy"
)
ORDER = 24
PAD = 1024
CLASSES = ("self", "adjacent", "near", "far")
SELF, ADJACENT, NEAR, FAR = range(4)

# Node counts per atom-pair kind.  ``production`` is what the assembler does
# (``near`` is the pair's own span-rule rung, the ``None`` entry), ``refined``
# is the independent reference and ``check`` is the second refinement that must
# agree with it before the reference is trusted.
PRODUCTION = dict(self=ORDER, adjacent=ORDER, near=None, far=8)
REFINED = dict(self=48, adjacent=48, near=256, far=24)
CHECKED = dict(self=96, adjacent=96, near=192, far=40)
TRANSFORM = np.array([[1.0, 1.0], [0.0, -1.0]])


def witness_cells(path=LOCALISE):
    """Return the cells the certificate's witness carries its energy on."""
    localise = json.loads(Path(path).read_text())
    return [int(entry["cell"]) for entry in localise["localisation"]["cells"]]


def atom_maps(geometry, count):
    """Return cell-to-atom and atom-to-cell incidence from the edge
    coefficient.

    ``edge_coefficient`` maps (component, cell, basis) rows onto (atom, affine
    power) columns.  A boundary segment is shared by the two cells either side
    of it, so an atom has one or two cells and every classification below reads
    that incidence rather than a geometric neighbour search.
    """
    coefficient = geometry["edge_coefficient"].tocoo()
    atoms = coefficient.col // 2
    cells = (coefficient.row // 3) % count
    pairs = np.unique(np.column_stack((cells, atoms)), axis=0)
    atoms_of_cell = [[] for _ in range(count)]
    cells_of_atom = [[] for _ in range(int(atoms.max()) + 1)]
    for cell, atom in pairs:
        atoms_of_cell[int(cell)].append(int(atom))
        cells_of_atom[int(atom)].append(int(cell))
    return atoms_of_cell, cells_of_atom


def cell_vertices(geometry, count):
    """Return the vertex incidence of every cell.

    The assembler's adjacency test compares atom endpoints, so the atoms'
    endpoints are mapped to shared vertex identifiers and a cell pair sharing
    one is adjacent.  A shared edge implies two shared vertices and a corner
    touch one, which is the classification the brief names.
    """
    from scipy.sparse import csr_matrix

    coefficient = geometry["edge_coefficient"].tocoo()
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)
    _, identifiers = np.unique(
        np.round(atoms.reshape(-1, 2), 12), axis=0, return_inverse=True
    )
    cell = (coefficient.row // 3) % count
    atom = coefficient.col // 2
    vertex = np.asarray(identifiers).reshape(-1)[2 * atom[:, None] + np.arange(2)]
    rows = np.repeat(cell, 2)
    return csr_matrix(
        (np.ones(len(rows)), (rows, vertex.reshape(-1))),
        shape=(count, int(np.max(vertex)) + 1),
    )


def near_cell_pairs(geometry, count, block=512):
    """Return a boolean mask of the cell pairs holding a regular-near atom pair.

    The criterion is :func:`persisted.near_pairs`, the classifier the near-pair
    rule and the report both use, swept in blocks of the first atom so every
    unordered pair is enumerated once and the all-pairs distance array is never
    more than one block wide.
    """
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)
    lengths = np.linalg.norm(atoms[:, 1] - atoms[:, 0], axis=1)
    centres = atoms.mean(axis=1)
    _, cells_of_atom = atom_maps(geometry, count)
    width = max(len(owners) for owners in cells_of_atom)
    owners = np.full((len(atoms), width), -1, dtype=np.int64)
    for atom, cells in enumerate(cells_of_atom):
        owners[atom, : len(cells)] = cells
    first, second = [], []
    for begin in range(0, len(atoms), block):
        chosen = np.arange(begin, min(begin + block, len(atoms)))
        one, two = instrument.near_pairs(atoms, lengths, centres, chosen)
        first.append(one)
        second.append(two)
    first = np.concatenate(first)
    second = np.concatenate(second)
    rows, columns = [], []
    for one in range(width):
        for two in range(width):
            left, right = owners[first, one], owners[second, two]
            keep = (left >= 0) & (right >= 0) & (left != right)
            rows.append(left[keep])
            columns.append(right[keep])
    rows = np.concatenate(rows)
    columns = np.concatenate(columns)
    mask = np.zeros((count, count), dtype=bool)
    mask[rows, columns] = True
    mask[columns, rows] = True
    return mask


def classify(geometry, count):
    """Return the class index of every ordered cell pair.

    The partition is applied in order of precedence: a cell with itself is
    ``self``, a pair sharing a vertex or edge is ``adjacent`` whatever its atom
    pairs, a pair holding a regular-near atom pair is ``near``, and the rest are
    ``far``.
    """
    klass = np.full((count, count), FAR, dtype=np.int8)
    klass[near_cell_pairs(geometry, count)] = NEAR
    shared = cell_vertices(geometry, count)
    shared = (shared @ shared.T).tocoo()
    keep = shared.row != shared.col
    klass[shared.row[keep], shared.col[keep]] = ADJACENT
    np.fill_diagonal(klass, SELF)
    return klass


def pair_quadratic(source, witness, chunk=64):
    """Return ``w_i.T (Q G)_ij w_j`` for every cell pair.

    ``Q`` is block diagonal, so a row block of the product is the operator's
    six rows scaled by the cell's metric, and the columns carry
    (component, cell, basis), which is read as one six-vector per cell.  Only
    one row block is held at a time, which keeps this off the 9.9 GB
    materialisation of ``Q G``.
    """
    metric = np.asarray(source["metric_blocks"], dtype=np.float64)
    matrix = np.asarray(source["operator"], dtype=np.float64)
    position = np.asarray(source["position"])
    count = source["count"]
    dimension = source["dimension"]
    values = np.asarray(witness, dtype=np.float64)[position].reshape(count, 6)
    cells = values.reshape(count, 2, 3)
    pairs = np.empty((count, count), dtype=np.float64)
    for begin in range(0, count, chunk):
        stop = min(begin + chunk, count)
        rows = position[6 * begin : 6 * stop]
        block = np.ascontiguousarray(matrix[rows]).reshape(stop - begin, 6, dimension)
        acted = np.einsum("cij,cjl->cil", metric[begin:stop], block, optimize=True)
        shaped = acted.reshape(stop - begin, 6, 2, count, 3)
        pairs[begin:stop] = np.einsum(
            "mk c j b,mk,j c b->mj", shaped, values[begin:stop], cells, optimize=True
        )
    return pairs


def class_excess(pairs, klass, witness, source, cells=None):
    """Return each class' numerator, metric weight and excess.

    ``cells`` restricts the sum to the pairs touching those cells, the region
    the replacement arms address.  The metric is block diagonal, so its whole
    weight belongs to the diagonal: the off-diagonal classes carry a numerator
    and no metric, and the four excesses sum to the whole.
    """
    count = klass.shape[0]
    if cells is None:
        selection = np.ones((count, count), dtype=bool)
    else:
        selection = np.zeros((count, count), dtype=bool)
        selection[np.asarray(cells)[:, None], np.arange(count)[None, :]] = True
        selection[np.arange(count)[:, None], np.asarray(cells)[None, :]] = True
    values = np.asarray(witness, dtype=np.float64)
    metric = np.asarray(source["metric_blocks"], dtype=np.float64)
    position = np.asarray(source["position"])
    local = values[position].reshape(count, 6)
    numerator = np.zeros(4)
    weight = np.zeros(4)
    for index in range(4):
        mask = (klass == index) & selection
        numerator[index] = float(pairs[mask].sum())
        if index == SELF:
            chosen = np.flatnonzero(np.diag(mask))
            if len(chosen):
                weight[index] = float(
                    np.einsum(
                        "ci,cij,cj->", local[chosen], metric[chosen], local[chosen]
                    )
                )
    mu0 = float(iron._MU0)
    return dict(
        numerator=[float(value) for value in numerator],
        metric=[float(value) for value in weight],
        excess=[
            float(value / mu0 - weight[index]) for index, value in enumerate(numerator)
        ],
        total_numerator=float(pairs[selection].sum()),
        metric_total=float(weight.sum()),
        total_excess=float(pairs[selection].sum() / mu0 - weight.sum()),
    )


def pair_geometry(atoms, first, second):
    """Return each pair's kind, orientation flips and own-rung node count.

    This reproduces ``tiledassembly._linear_edge_mutual``'s classification and
    orientation: a coincident pair is ``self``, a pair sharing an endpoint is
    ``adjacent`` and is re-oriented so the shared point leads, a pair inside
    three summed lengths is ``near`` at its span-rule rung, and the rest are
    ``far`` at eight nodes.  Reproducing the orientation is what lets a
    recomputed pair be compared with the published entry at all.
    """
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
    nodes = np.full(len(first), 8, dtype=np.int64)
    nodes[kind == SELF] = ORDER
    nodes[kind == ADJACENT] = ORDER
    nodes[kind == NEAR] = ladder[kind == NEAR]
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


def evaluate(atoms, first, second, level):
    """Return the ``(2, 2)`` mutual block of every pair at ``level``'s nodes.

    ``level`` names the node count of each kind; a ``None`` entry keeps the
    pair's own span-rule rung.  ``near`` and ``far`` share the smooth
    evaluator family, so the kind sets the family and the level sets the nodes.
    """
    geometry = pair_geometry(atoms, first, second)
    kind = geometry["kind"]
    nodes = geometry["nodes"].copy()
    for index, name in enumerate(CLASSES):
        if level.get(name) is not None:
            nodes[kind == index] = int(level[name])
    families = {SELF: "self", ADJACENT: "adjacent", NEAR: "regular", FAR: "regular"}
    blocks = np.empty((len(first), 2, 2))
    for index in range(4):
        for value in np.unique(nodes[kind == index]):
            selected = np.flatnonzero((kind == index) & (nodes == value))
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


def check_against_owner(atoms, first, second):
    """Compare recomputed production blocks with ``_linear_edge_mutual``.

    The owner integrates every atom pair in one sweep, so restricting the
    comparison to the atoms these pairs span and reading their entries back is
    an exact check of the orientation and the classification: a pair that is
    re-oriented wrongly differs by a sign, not by rounding.
    """
    involved = np.unique(np.concatenate((first, second)))
    local = np.full(len(atoms), -1, dtype=np.int64)
    local[involved] = np.arange(len(involved))
    owner = tiled._linear_edge_mutual(atoms[involved], iron._PLAN, ORDER)
    owner = np.asarray(owner).reshape(len(involved), 2, len(involved), 2)
    ours = evaluate(atoms, first, second, PRODUCTION)
    expected = owner[local[first], :, local[second], :]
    difference = np.abs(ours - expected)
    scale = float(np.abs(expected).max()) if expected.size else 0.0
    return dict(
        pairs=int(len(first)),
        largest=float(difference.max()) if difference.size else 0.0,
        relative=float(difference.max() / scale) if scale else 0.0,
        owner_scale=scale,
    )


def replacement(source, geometry, witness, klass, name, level):
    """Return the operator with one class' interaction entries replaced.

    The reference is the difference between the refined and the production
    mutual over the class' atom pairs, applied through two contracted
    coefficients.  Adding the difference leaves every other entry, and every
    other class' share of the same entry, exactly as published, so an arm
    measures that class and nothing else.
    """
    count = source["count"]
    atoms_of_cell, cells_of_atom = atom_maps(geometry, len(geometry["gram"]))
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)
    edge = geometry["edge_coefficient"].tocsr()
    gram = np.asarray(geometry["gram"], dtype=np.float64)
    index = CLASSES.index(name)
    operator = np.array(source["operator"], dtype=np.float64)
    rows_of = {
        cell: np.concatenate(
            [3 * component * count + 3 * cell + np.arange(3) for component in range(2)]
        )
        for cell in witness
    }
    receipt = dict(
        class_index=int(index),
        level=level,
        pairs=0,
        cells=0,
        largest_energy_delta=0.0,
        reference_delta=0.0,
        check_delta=0.0,
        partner_cells=0,
    )
    for cell in witness:
        mine = np.sort(np.asarray(atoms_of_cell[int(cell)]))
        local = {int(atom): slot for slot, atom in enumerate(mine)}
        first = np.repeat(mine, len(atoms))
        second = np.tile(np.arange(len(atoms)), len(mine))
        production = evaluate(atoms, first, second, PRODUCTION)
        refined = evaluate(atoms, first, second, REFINE_LEVELS[level])
        checked = evaluate(atoms, first, second, REFINE_LEVELS["check"])
        # The class is a property of the cell pair, so the cell itself is a
        # partner of the self-cell class and is not excluded here: the diagonal
        # block is where the metric weight sits, and an arm that skipped it
        # would replace nothing at all.
        member = np.zeros(len(first), dtype=bool)
        for atom_index, atom in enumerate(second):
            for owner in cells_of_atom[int(atom)]:
                if klass[cell, owner] == index:
                    member[atom_index] = True
        if not member.any():
            continue
        # An interaction entry belongs to one unordered cell pair, so a pair
        # whose two cells are both in the witness is patched by the lower cell
        # id alone.  Patching it from both sides would add the same refined
        # delta twice and double the class being measured.  A partner outside
        # the witness is reached from the witness side only and is patched
        # once.
        partners = sorted(
            {
                int(owner)
                for atom in second[member]
                for owner in cells_of_atom[int(atom)]
                if klass[cell, owner] == index
                and (owner not in witness or int(owner) >= int(cell))
            }
        )
        columns = np.sort(
            np.concatenate([2 * np.asarray(partners), 2 * np.asarray(partners) + 1])
        )
        p_atoms = np.unique(
            np.concatenate(
                [np.asarray(atoms_of_cell[int(owner)]) for owner in partners]
            )
        )
        slot = {int(atom): rank for rank, atom in enumerate(p_atoms)}
        left_columns = np.sort(np.concatenate([2 * mine, 2 * mine + 1]))
        delta = np.zeros((2 * len(mine), 2 * len(p_atoms)))
        check = np.zeros_like(delta)
        energy = np.zeros_like(delta)
        for atom_index in np.flatnonzero(member):
            atom = int(second[atom_index])
            if atom not in slot:
                continue
            row = 2 * local[int(first[atom_index])]
            column = 2 * slot[atom]
            energy[row : row + 2, column : column + 2] = production[atom_index]
            delta[row : row + 2, column : column + 2] = (
                refined[atom_index] - production[atom_index]
            )
            check[row : row + 2, column : column + 2] = (
                checked[atom_index] - production[atom_index]
            )
        left_coefficient = edge[rows_of[cell]][:, left_columns]
        right_coefficient = edge[:, columns]
        change = np.asarray(left_coefficient @ delta @ right_coefficient.T)
        change_check = np.asarray(left_coefficient @ check @ right_coefficient.T)
        shaped = change.reshape(2, 3, 2, count, 3)
        shaped_check = change_check.reshape(2, 3, 2, count, 3)
        for partner in partners:
            if partner == cell:
                block = shaped[:, :, :, partner, :].reshape(6, 6)
                block_check = shaped_check[:, :, :, partner, :].reshape(6, 6)
                correction = np.linalg.inv(gram[cell]) @ block
                operator[np.ix_(rows_of[cell], rows_of[cell])] += correction
                receipt["largest_energy_delta"] = max(
                    receipt["largest_energy_delta"], float(np.abs(block).max())
                )
                receipt["reference_delta"] = max(
                    receipt["reference_delta"], float(np.abs(block).max())
                )
                receipt["check_delta"] = max(
                    receipt["check_delta"], float(np.abs(block_check).max())
                )
                continue
            block = shaped[:, :, :, partner, :].reshape(2, 3, 6)
            block_check = shaped_check[:, :, :, partner, :].reshape(2, 3, 6)
            columns_partner = rows_of[partner]
            left_correction = np.empty((6, 6))
            right_correction = np.empty((6, 6))
            inverse_cell, inverse_partner = (
                np.linalg.inv(gram[cell]),
                np.linalg.inv(gram[partner]),
            )
            for component in range(2):
                left_correction[3 * component : 3 * (component + 1)] = (
                    inverse_cell @ block[component]
                )
                right_correction[3 * component : 3 * (component + 1)] = (
                    inverse_partner @ block[component].T
                )
            operator[np.ix_(rows_of[cell], columns_partner)] += left_correction
            operator[np.ix_(columns_partner, rows_of[cell])] += right_correction
            receipt["largest_energy_delta"] = max(
                receipt["largest_energy_delta"], float(np.abs(block).max())
            )
            receipt["reference_delta"] = max(
                receipt["reference_delta"], float(np.abs(block).max())
            )
            receipt["check_delta"] = max(
                receipt["check_delta"], float(np.abs(block_check).max())
            )
        receipt["pairs"] += int(member.sum())
        receipt["cells"] += 1
        receipt["partner_cells"] += len(partners)
    return operator, receipt


REFINE_LEVELS = {"refined": REFINED, "check": CHECKED}


def certify(source, operator, label, *, shift_high=2.0e-12, bisections=8):
    """Certify an in-memory operator and return its receipt row and witness."""
    staged = instrument.stage(dict(source, matrix=operator))
    del operator
    result = certificate.certify(
        staged,
        iterations=12,
        seed=20261203,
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
    row["stamp"] = datetime.now(timezone.utc).isoformat()
    return row, result.get("witness")


def stage_operator(operator=None):
    """Load, stage and return the published operator's measurement source."""
    from scripts.iron_graded_refinement.measure import west_inputs

    inputs = west_inputs()
    source = instrument.stage(
        instrument.load(LABEL, inputs, operator=operator or OPERATOR)
    )
    return source


def mesh_geometry():
    """Return the graded mesh and its linear geometry without the operator."""
    from scripts.iron_graded_refinement.measure import west_inputs

    inputs = west_inputs()
    cells = iron._mesh(inputs["region"], instrument.cell_size(LABEL, inputs))
    return cells, iron.linear_magnetisation_geometry(cells.polygons)


def run_split(source, output):
    """Split the witness quadratic form by class and write the receipt."""
    began = time.monotonic()
    witness = np.load(WITNESS)
    cells = witness_cells()
    klass = classify(source["geometry"], source["count"])
    pairs = pair_quadratic(source, witness)
    wholes = class_excess(pairs, klass, witness, source)
    touched = class_excess(pairs, klass, witness, source, cells=cells)
    totals = np.bincount(klass.ravel(), minlength=4)
    receipt = dict(
        stamp=datetime.now(timezone.utc).isoformat(),
        cells=int(source["count"]),
        unknowns=int(source["dimension"]),
        geometry_digest=source["geometry_digest"],
        witness_cells=[int(cell) for cell in cells],
        witness_norm=float(np.linalg.norm(witness)),
        operator_path=str(source["path"]),
        quotients=dict(
            pair_total=float(pairs.sum() / (iron._MU0 * wholes["metric_total"])),
            metric_quadratic=float(wholes["metric_total"]),
        ),
        classes={
            name: dict(
                cell_pairs=int(totals[index]),
                cell_pair_share=float(totals[index] / (source["count"] ** 2)),
                numerator=wholes["numerator"][index],
                numerator_share=float(
                    wholes["numerator"][index] / wholes["total_numerator"]
                ),
                excess=wholes["excess"][index],
                excess_share=float(wholes["excess"][index] / wholes["total_excess"]),
                touching=dict(
                    numerator=touched["numerator"][index],
                    numerator_share=float(
                        touched["numerator"][index] / touched["total_numerator"]
                    ),
                    excess=touched["excess"][index],
                    excess_share=float(
                        touched["excess"][index] / touched["total_excess"]
                    ),
                ),
            )
            for index, name in enumerate(CLASSES)
        },
        total=dict(
            numerator=wholes["total_numerator"],
            numerator_over_mu0=wholes["total_numerator"] / iron._MU0,
            metric=wholes["metric_total"],
            excess=wholes["total_excess"],
            touching_numerator=touched["total_numerator"],
            touching_excess=touched["total_excess"],
        ),
        seconds=time.monotonic() - began,
    )
    instrument.write(Path(output) / "split.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operator", type=Path, default=OPERATOR)
    parser.add_argument("--mode", choices=("split", "arm", "check"), default="split")
    parser.add_argument("--arms", nargs="+", default=list(CLASSES))
    parser.add_argument(
        "--shift-high",
        type=float,
        default=2.0e-12,
        help="first positive shift tried when the zero shift fails to factor; "
        "each factorization of the reduced operator costs about six minutes "
        "on a CPU partition, so a shift near the measured eigenvalue saves "
        "most of the certificate's wall clock",
    )
    parser.add_argument(
        "--bisections",
        type=int,
        default=8,
        help="halvings of the shift bracket; each costs one factorization",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="read a class receipt that already exists, so a rerun after a "
        "failure does not re-certify it",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def report(row):
        print(json.dumps(row, default=float), flush=True)

    cells = witness_cells()
    if args.mode == "check":
        mesh, geometry = mesh_geometry()
        atoms = np.asarray(geometry["atoms"], dtype=np.float64)
        atoms_of_cell, _ = atom_maps(geometry, len(mesh.polygons))
        mine = np.sort(
            np.unique(
                np.concatenate([np.asarray(atoms_of_cell[int(cell)]) for cell in cells])
            )
        )
        spread = np.random.default_rng(20261204).choice(
            len(atoms), size=2 * len(mine), replace=False
        )
        subset = np.unique(np.concatenate((mine, spread)))
        first = np.repeat(subset, len(subset))
        second = np.tile(subset, len(subset))
        result = check_against_owner(atoms, first, second)
        report(result)
        instrument.write(args.output / "check.json", result)
        return

    source = stage_operator(args.operator)
    report(
        dict(
            stage="loaded",
            cells=int(source["count"]),
            unknowns=int(source["dimension"]),
            geometry_digest=source["geometry_digest"],
        )
    )
    geometry = source["geometry"]
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)
    atoms_of_cell, _ = atom_maps(geometry, source["count"])

    if args.mode == "split":
        receipt = run_split(source, args.output)
        report(
            dict(
                stage="split",
                total=receipt["total"],
                classes={name: receipt["classes"][name]["excess"] for name in CLASSES},
            )
        )
        return

    if not (args.output / "split.json").exists():
        run_split(source, args.output)
    klass = classify(geometry, source["count"])
    for name in args.arms:
        began = time.monotonic()
        path = args.output / f"arm-{name}.json"
        if args.reuse and path.exists():
            report(json.loads(path.read_text()))
            continue
        operator, receipt = replacement(source, geometry, cells, klass, name, "refined")
        receipt["arm"] = name
        receipt["convergence"] = abs(
            receipt["check_delta"] - receipt["reference_delta"]
        ) / max(receipt["reference_delta"], 1e-300)
        if receipt["pairs"] == 0:
            raise SystemExit(
                f"the {name} arm replaced no interaction, so it certifies the "
                "published operator and measures nothing"
            )
        receipt["build_seconds"] = time.monotonic() - began
        report(
            dict(
                stage="patched",
                **{
                    key: receipt[key]
                    for key in (
                        "arm",
                        "pairs",
                        "cells",
                        "partner_cells",
                        "largest_energy_delta",
                        "reference_delta",
                        "check_delta",
                        "build_seconds",
                    )
                },
            )
        )
        row, vector = certify(
            source,
            operator,
            f"term-split-{name}",
            shift_high=args.shift_high,
            bisections=args.bisections,
        )
        receipt["certificate"] = row
        if vector is not None:
            np.save(args.output / f"arm-{name}-witness.npy", vector)
        instrument.write(path, receipt)
        report(row)


if __name__ == "__main__":
    main()
