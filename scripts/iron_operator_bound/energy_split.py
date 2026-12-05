"""Split the graded operator's energy-bound witness by energy component.

The demagnetisation bound is ``0 <= x.T Q G x <= mu0 x.T Q x``.  The graded
16/80 WEST operator, assembled under the span-scaled near-pair rule, sits above
it by 8.96e-8, and every interaction class has been cleared by quadrature.  This
module asks a different question: of the two energies that make the quotient,
which one is wrong, and where does the discrete form first depart from the
continuous identity the bound rests on?

The continuous identity is

    integral M . B_demag dV = mu0 ( integral |M|^2 dV - integral |H|^2 dV )

with ``H = B_demag / mu0 - M`` the demagnetising field of the same
magnetisation.  It makes the quotient at most one because ``integral |H|^2`` is
a square.  Its discrete counterpart, as the assembler writes it, is

    E = E_edge + E_cross + E_cross.T + E_volume      (the bound-current
                                                      mutual, i.e. Q G)
    mu0 Q                                            (the local polynomial
                                                      Gram the metric repeats)

and the bound holds exactly when ``mu0 Q - E`` is positive semidefinite — when
the assembled energy is the same quadrature of the same test space that the
magnetisation energy is.

Three measurements are made here:

``witness``
    Split the published certificate witness into ``w.T sym(QG) w``,
    ``w.T skew(QG) w`` and ``mu0 w.T Q w``, and compare each witness cell's
    diagonal metric entry with the analytic integral of its basis product.
``shell``
    Assemble the gate shell's four energy terms exactly and measure the largest
    quotient under the delivered quadrature of each term and under a converged
    one, so the term whose quadrature alone breaks the bound is named.
``identity``
    On the same shell, report each term's quadratic in the witness direction
    against ``mu0 w.T Q w``, so the term carrying the departure is visible
    directly rather than only through the quotient.

Run it with the shared interpreter on a compute partition::

    JAX_PLATFORMS=cpu python scripts/iron_operator_bound/energy_split.py \\
        --mode witness --output <run-dir>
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
from scripts.iron_operator_bound.term_split import (  # noqa: E402
    LABEL,
    OPERATOR,
    ORDER,
    WITNESS,
    witness_cells,
)

assert jax.config.jax_enable_x64

ANALYTIC_ORDER = 20


def west_source(operator=OPERATOR):
    """Return the published operator staged with its metric and geometry."""
    from scripts.iron_graded_refinement.measure import west_inputs

    inputs = west_inputs()
    return instrument.stage(instrument.load(LABEL, inputs, operator=operator))


def applied(source, vector):
    """Return ``Q G x`` for one state, without materialising ``Q G``.

    ``G x`` is the operator times the state; the metric is then applied to its
    rows.  This is the energy form the certificate reads and the one the bound
    sits on, so every component of the split is measured against it.
    """
    returned = instrument.cellwise(
        np.asarray(source["metric_blocks"], dtype=np.float64),
        np.asarray(source["operator"], dtype=np.float64) @ np.asarray(vector),
    )
    return np.asarray(returned)


def witness_split(source, witness):
    """Return the sym, skew and metric energies of one witness direction."""
    vector = np.asarray(witness, dtype=np.float64)
    metric = np.asarray(source["metric_blocks"], dtype=np.float64)
    weighted = instrument.cellwise(metric, vector)
    energy = applied(source, vector)
    symmetric = float(vector @ energy)
    # The quadratic form of any skew matrix vanishes identically, so the skew
    # energy is reported as that zero and the antisymmetry itself is measured
    # with two probe vectors, where a genuinely skew pairing shows up.
    metric_quadratic = float(weighted @ vector)
    mu0 = float(iron._MU0)
    generator = np.random.default_rng(20261204)
    skew = 0.0
    scale = 0.0
    for _ in range(2):
        left = generator.normal(size=len(vector))
        right = generator.normal(size=len(vector))
        one = float(left @ applied(source, right))
        other = float(right @ applied(source, left))
        skew = max(skew, abs(one - other) / 2.0)
        scale = max(scale, abs(one), abs(other))
    return dict(
        sym=symmetric,
        skew_quadratic=0.0,
        skew_probe=skew,
        skew_relative=skew / scale if scale else 0.0,
        metric_quadratic=metric_quadratic,
        mu0_metric=mu0 * metric_quadratic,
        quotient=symmetric / (mu0 * metric_quadratic),
        excess=symmetric / (mu0 * metric_quadratic) - 1.0,
        sym_equals_energy=symmetric - float(vector @ energy),
    )


def analytic_gram(polygon, centre, scale, order=ANALYTIC_ORDER):
    """Return the cell's Gram block from a high-order section rule.

    The delivered block is a six-node section rule; the basis product times the
    axisymmetric measure ``2*pi*r`` is a cubic polynomial, so a converged rule
    reproduces its integral.  Comparing the two says whether the metric the
    quotient divides by is the integral the continuous identity uses.
    """
    from nova.biot.sectionaverage import section_nodes

    points, weights = section_nodes(polygon, order)
    basis = np.column_stack((np.ones(len(points)), (points - centre) / scale))
    volume_weight = 2 * np.pi * points[:, 0] * weights
    return basis.T @ (volume_weight[:, None] * basis)


def metric_ratios(source, cells):
    """Return, per witness cell, the delivered metric entry over its integral."""
    geometry = source["geometry"]
    centres = np.asarray(geometry["centres"])
    scales = np.asarray(geometry["scale"])
    polygons = source["cells"].polygons
    delivered = np.asarray(geometry["gram"], dtype=np.float64)
    rows = []
    for cell in cells:
        exact = analytic_gram(polygons[cell], centres[cell], scales[cell])
        diagonal = np.diag(delivered[cell])
        integral = np.diag(exact)
        rows.append(
            dict(
                cell=int(cell),
                delivered=float(diagonal.sum()),
                integral=float(integral.sum()),
                ratio_diagonal=[float(value) for value in diagonal / integral],
                ratio_total=float(diagonal.sum() / integral.sum()),
                relative_block=float(
                    np.abs(delivered[cell] - exact).max() / np.abs(exact).max()
                ),
            )
        )
    return rows


def energy_pieces(
    polygons, order=ORDER, boundary_order=None, vol_order=None, vol_refine=None
):
    """Return the four assembled energy terms of one mesh.

    This mirrors ``linear_galerkin_cell_interaction`` term for term: the affine
    edge mutual, the affine-edge against uniform-volume moments, and the volume
    potential of the constant curl current.  Every term is kept apart so one can
    be replaced by a converged rule and the others left at the delivered one.
    """
    geometry = iron.linear_magnetisation_geometry(polygons)
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)
    packed = tiled._polygon_current_geometry(polygons)
    edge = geometry["edge_coefficient"].tocsr()
    volume = geometry["volume_coefficient"].tocsr()
    mutual = tiled._linear_edge_mutual(atoms, iron._PLAN, order)
    edge_energy = np.asarray((edge @ mutual) @ edge.T)
    del mutual
    section = boundary_order if boundary_order is not None else max(6, order // 2)
    nodes, weights = np.polynomial.legendre.leggauss(section)
    parameter, weights = (nodes + 1) / 2, weights / 2
    edge_volume = np.empty((2 * len(atoms), len(polygons)))
    for begin in range(0, len(atoms), 256):
        block = atoms[begin : begin + 256]
        points = block[:, :1] + parameter[None, :, None] * (block[:, 1:] - block[:, :1])
        flux = tiled._polygon_current_response(
            polygons, points.reshape(-1, 2), iron._PLAN, packed=packed, flux_only=True
        )[0]
        flux = flux.reshape(len(block), section, len(polygons))
        moments = np.einsum(
            "eqc,q,qp,e->epc",
            flux,
            weights,
            np.column_stack((np.ones(section), parameter)),
            np.linalg.norm(block[:, 1] - block[:, 0], axis=1),
        )
        edge_volume[2 * begin : 2 * (begin + len(block))] = moments.reshape(
            -1, len(polygons)
        )
    cross = np.asarray((edge @ edge_volume) @ volume.T)
    coarse = vol_order if vol_order is not None else tiled._volume_section_order(order)
    fine = (
        vol_refine
        if vol_refine is not None
        else tiled._volume_near_section_order(order)
    )
    potential = np.asarray(
        (
            volume
            @ tiled.volume_mutual(
                polygons,
                iron._PLAN,
                packed=packed,
                section_order=coarse,
                refine_order=fine,
            )
        )
        @ volume.T
    )
    total = edge_energy + cross + cross.T + potential
    return dict(
        geometry=geometry,
        edge=edge_energy,
        cross=cross,
        volume=potential,
        total=(total + total.T) / 2,
    )


def shell_source(energy, gram):
    """Return an assembled shell energy as an interaction the owner certifies.

    ``energy`` is the term sum the assembler writes, in the operator's
    component-major order, and ``gram`` is the same linear geometry's
    three-by-three basis Gram.  The metric is the six-by-six block diagonal the
    persisted instrument carries, and the interaction is its inverse applied to
    the energy rows, so ``block_quotient.certify`` decides the same largest
    metric-weighted quotient it decides for a published operator.
    """
    from scipy.sparse import coo_matrix

    metric = instrument.gram_metric(np.asarray(gram, dtype=np.float64))
    count = metric.shape[0]
    dimension = 6 * count
    spread = instrument.layout(count).reshape(-1, 6)
    rows = np.repeat(spread, 6, axis=1).reshape(-1)
    columns = np.tile(spread, (1, 6)).reshape(-1)
    assembled = coo_matrix(
        (metric.reshape(-1), (rows, columns)), shape=(dimension, dimension)
    ).tocsr()
    root = instrument.symmetric_square_root(metric)
    return instrument.stage(
        dict(
            label=LABEL,
            count=count,
            dimension=dimension,
            load_seconds=0.0,
            position=instrument.layout(count),
            matrix=np.linalg.solve(
                assembled.toarray(), np.asarray(energy, dtype=np.float64)
            ),
            metric=metric,
            root=root,
            inverse=np.linalg.inv(root),
        )
    )


def generalized_maximum(energy, gram):
    """Return the largest metric-weighted quotient and its witness direction.

    The largest generalized eigenvalue is what ``block_quotient.certify``
    decides for a published operator, so the shell is read by the same
    certificate rather than by a second eigensolver.
    """
    row = certificate.certify(
        shell_source(energy, gram),
        label="gate shell",
        shift_high=1.0,
        bisections=40,
    )
    return dict(
        maximum=float(row["maximum"]),
        excess=float(row["maximum"] - 1.0),
        witness=np.asarray(row["witness"], dtype=np.float64),
    )


def shell_pieces(polygons):
    """Return the delivered gate-shell assembly and its quotient."""
    gram = iron.linear_magnetisation_geometry(polygons)["gram"]
    delivered = energy_pieces(polygons)
    return gram, delivered, generalized_maximum(delivered["total"], gram)


def term_departure(pieces, gram, witness):
    """Return each energy term's quadratic in a witness direction.

    ``witness`` is the state the delivered assembly's largest quotient sits on,
    in the operator's component-major order, so each term is read with the same
    state the bound is measured at rather than a re-solved one.
    """
    mu0 = float(iron._MU0)
    vector = np.asarray(witness, dtype=np.float64)
    metric = float(vector @ instrument.cellwise(instrument.gram_metric(gram), vector))
    returns = dict(
        metric=metric,
        mu0_metric=mu0 * metric,
        edge=float(vector @ (pieces["edge"] @ vector)),
        cross=float(vector @ (pieces["cross"] @ vector)),
        volume=float(vector @ (pieces["volume"] @ vector)),
    )
    returns["cross_total"] = 2.0 * returns["cross"]
    returns["total"] = returns["edge"] + returns["cross_total"] + returns["volume"]
    returns["quotient"] = returns["total"] / (mu0 * metric)
    return returns


def run_witness(output):
    """Split the published certificate witness and write the receipt."""
    began = time.monotonic()
    source = west_source()
    witness = np.load(WITNESS)
    cells = witness_cells()
    split = witness_split(source, witness)
    ratios = metric_ratios(source, cells)
    receipt = dict(
        stamp=datetime.now(timezone.utc).isoformat(),
        label=LABEL,
        cells=int(source["count"]),
        unknowns=int(source["dimension"]),
        operator_path=str(source["path"]),
        geometry_digest=source["geometry_digest"],
        module=iron.__file__,
        cwd=str(Path.cwd().resolve()),
        witness_cells=cells,
        witness_norm=float(np.linalg.norm(witness)),
        split=split,
        metric_ratios=ratios,
        seconds=time.monotonic() - began,
    )
    instrument.write(Path(output) / "witness-split.json", receipt)
    print(json.dumps(receipt["split"], default=float), flush=True)
    for row in ratios:
        print(json.dumps(row, default=float), flush=True)
    return receipt


def run_shell(output, volume_order=12):
    """Assemble the gate shell and measure each term's quadrature departure.

    ``volume_order`` sets the distant-pair section rule of the volume-potential
    arms; the near pairs are always refined to 24, the next rule above the
    delivered 12, so the arm is the smallest step that can show the term moving.
    """
    began = time.monotonic()
    field = iron.graded_cell_size(
        [0.28, 0.4], [-0.4, 0.4], fine=0.016, coarse=0.08, cells_across=20
    )
    cells = iron._mesh(iron.gate_shell(), field)
    polygons = cells.polygons
    gram, delivered, extreme = shell_pieces(polygons)
    witness = extreme["witness"]
    terms = term_departure(delivered, gram, witness)
    arms = {}

    def receipt():
        return dict(
            stamp=datetime.now(timezone.utc).isoformat(),
            label=LABEL,
            cells=int(len(polygons)),
            unknowns=int(6 * len(polygons)),
            module=iron.__file__,
            cwd=str(Path.cwd().resolve()),
            delivered=dict(maximum=extreme["maximum"], excess=extreme["excess"]),
            terms=terms,
            arms=arms,
            seconds=time.monotonic() - began,
        )

    for name, options in (
        ("delivered", {}),
        ("boundary-24", dict(boundary_order=24)),
        (
            f"volume-{volume_order}-24",
            dict(vol_order=volume_order, vol_refine=24),
        ),
        (
            "converged",
            dict(boundary_order=24, vol_order=volume_order, vol_refine=24),
        ),
    ):
        if name == "delivered":
            result = extreme
        else:
            pieces = energy_pieces(polygons, **options)
            result = generalized_maximum(pieces["total"], gram)
        arms[name] = dict(
            maximum=result["maximum"],
            excess=result["excess"],
        )
        print(json.dumps(dict(arm=name, **arms[name])), flush=True)
        instrument.write(Path(output) / "shell-arms.json", receipt())
    return receipt()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("witness", "shell"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--volume-order", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "witness":
        run_witness(args.output)
    else:
        run_shell(args.output, volume_order=args.volume_order)


if __name__ == "__main__":
    main()
