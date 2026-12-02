"""Measure the demagnetisation quotient across near-pair node rules.

The affine edge mutual integrates each regular-near atom pair at a node count
chosen by :func:`nova.biot.tiledassembly._near_edge_nodes` from the pair's
elongation.  This script assembles the same strip families the bound tests use
and reports the metric-weighted quotient and the energy witness' eigen-residual
for three rules: the delivered single count, the elongation ladder, and a rule
whose count is scaled by span over separation with a stated constant.

    python scripts/iron_operator_bound/span_rule.py --output <dir> --tag run

Every row lands in ``<output>/span-rule-<tag>.jsonl`` as soon as it completes, so
an expiry loses one row rather than the sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import shapely

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from nova.biot import tiledassembly  # noqa: E402

assert jax.config.jax_enable_x64

_STRIP_WIDTH = 0.009375
_STRIP_LENGTH = 0.6096
_MU0 = iron._MU0

# (name, resolution) triples.  Zero is the delivered single count; the ladder
# is the rule main carries; ``span`` is the candidate this node measures.
RULES = (("delivered", 0.0), ("ladder", 2.0), ("span", float(np.pi)))

# The rules this process measures; main() narrows it when ``--rule`` is given.
ACTIVE = RULES


def _single_strip(aspect, rows=8):
    """One column of cells, each ``aspect`` strip-widths tall."""
    dz = _STRIP_WIDTH * aspect
    region = shapely.box(4.9, 0.0, 4.9 + _STRIP_WIDTH, rows * dz)
    field = iron.CellSizeField(lambda radial: _STRIP_WIDTH, lambda vertical: dz)
    return iron._mesh(region, field)


def _four_column_strip(aspect, rows=8):
    """Four columns by eight rows, each cell ``aspect`` strip-widths tall."""
    dz = _STRIP_WIDTH * aspect
    region = shapely.box(4.9, 0.0, 4.9 + 4 * _STRIP_WIDTH, rows * dz)
    field = iron.CellSizeField(lambda radial: _STRIP_WIDTH, lambda vertical: dz)
    return iron._mesh(region, field)


def _elongated_strip(along):
    """The single-column strip of the bound test: fixed length, ``along`` rows."""
    region = shapely.box(4.9, 0.0, 4.9 + _STRIP_WIDTH, _STRIP_LENGTH)
    field = iron.CellSizeField(
        lambda radial: _STRIP_WIDTH, lambda vertical: _STRIP_LENGTH / along
    )
    return iron._mesh(region, field)


def _compact_shell():
    """The compact 40 mm shell of the linear spectral gate."""
    field = iron.graded_cell_size(
        [0.28, 0.4], [-0.4, 0.4], fine=0.04, coarse=0.04, cells_across=20
    )
    return iron._mesh(iron.gate_shell(), field)


def _pin_shell():
    """The operator pin's compact shell: the 0.9-1 m shell at uniform 40 mm."""
    from scripts.iron_linear_magnetisation.controls import shell

    return iron._mesh(shell(), 0.04)


def _graded_shell():
    """The closed shell meshed at the graded 16/80 mm cell sizes."""
    field = iron.graded_cell_size(
        [0.28, 0.4], [-0.4, 0.4], fine=0.016, coarse=0.08, cells_across=20
    )
    return iron._mesh(iron.gate_shell(), field)


def _aspects(cells):
    values = []
    for polygon in cells.polygons:
        bounds = shapely.Polygon(polygon).bounds
        width = bounds[2] - bounds[0]
        height = bounds[3] - bounds[1]
        values.append(max(width, height) / min(width, height))
    return np.asarray(values)


def _quotient(cells):
    """Return the bound quotient and the witness eigendecomposition residual."""
    operator, blocks = iron.linear_galerkin_cell_interaction(
        cells.polygons, plan=iron._PLAN
    )
    spectrum = iron.galerkin_block_spectrum(blocks, operator, witness=True)
    metric = spectrum["metric"]
    energy = metric @ np.asarray(operator) / _MU0
    energy = (energy + energy.T) / 2
    vector = spectrum["witness"]
    residual = float(
        np.linalg.norm(energy @ vector - spectrum["maximum"] * (metric @ vector))
        / np.linalg.norm(energy @ vector)
    )
    return spectrum["maximum"], residual


def _near_work(cells, name):
    """Return the near-pair node-count population and its quadrature work.

    The regular-near atom pairs are the only class the near rule moves, and the
    tensor rule evaluates ``nodes * nodes`` entries per pair, so the work each
    rule assigns the class is ``sum(nodes ** 2)`` over the pairs it selects.
    """
    totals = {}
    original = tiledassembly._near_edge_nodes

    def record(order, span, separation, ladder=tiledassembly._EDGE_ATOM_NODE_LADDER):
        nodes = original(order, span, separation, ladder)
        for value in np.atleast_1d(nodes):
            totals[float(value)] = totals.get(float(value), 0) + 1
        return nodes

    rows = []
    configured = tiledassembly._EDGE_ATOM_RESOLUTION
    for rule, resolution in ACTIVE:
        totals.clear()
        tiledassembly._EDGE_ATOM_RESOLUTION = resolution
        tiledassembly._near_edge_nodes = record
        clock = time.perf_counter()
        try:
            operator, blocks = iron.linear_galerkin_cell_interaction(
                cells.polygons, plan=iron._PLAN
            )
            del operator, blocks
        finally:
            tiledassembly._near_edge_nodes = original
            tiledassembly._EDGE_ATOM_RESOLUTION = configured
        wall = time.perf_counter() - clock
        work = sum(count * value * value for value, count in totals.items())
        rows.append(
            dict(
                case=f"work:{name}",
                work_case=name,
                rule=rule,
                resolution=resolution,
                cells=len(cells.polygons),
                pairs=int(sum(totals.values())),
                nodes={str(int(k)): v for k, v in sorted(totals.items())},
                work=float(work),
                wall=float(wall),
            )
        )
    return rows


def _case(name, family, nominal, builder, *args):
    cells = builder(*args)
    aspects = _aspects(cells)
    rows = []
    for rule, resolution in ACTIVE:
        tiledassembly._EDGE_ATOM_RESOLUTION = resolution
        clock = time.perf_counter()
        maximum, residual = _quotient(cells)
        rows.append(
            dict(
                case=name,
                family=family,
                nominal_aspect=nominal,
                rule=rule,
                resolution=resolution,
                cells=len(cells.polygons),
                median_aspect=float(np.median(aspects)),
                maximum=maximum,
                residual=residual,
                wall=time.perf_counter() - clock,
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", default="run")
    parser.add_argument(
        "--select",
        nargs="+",
        default=["four", "single", "elongated", "shell"],
        help="four, single, elongated, shell, or <family>:<aspect> for one case",
    )
    parser.add_argument(
        "--rule",
        nargs="*",
        default=[name for name, _ in RULES],
        help="restrict the sweep to these rules, one process per rule",
    )
    args = parser.parse_args()
    global ACTIVE
    ACTIVE = tuple(rule for rule in RULES if rule[0] in args.rule)
    args.output.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            dict(
                revision=_revision(),
                module=iron.__file__,
                cwd=str(Path.cwd()),
                rules=[name for name, _ in RULES],
            )
        ),
        flush=True,
    )
    receipt = args.output / f"span-rule-{args.tag}.jsonl"
    with receipt.open("a") as stream:

        def emit(rows):
            for row in rows:
                stream.write(json.dumps(row) + "\n")
            stream.flush()

        four = (4.0, 6.0, 8.128, 10.0, 12.0, 16.3, 32.5, 65.0, 130.0)
        elongated = ((8, 16.256), (4, 32.512), (2, 65.024), (1, 130.048))
        strips = {
            "four": (_four_column_strip, "four-column"),
            "single": (_single_strip, "single-column"),
        }

        def sweep(family, aspects):
            builder, label = strips[family]
            for aspect in aspects:
                emit(_case(f"{family}-{aspect}", label, aspect, builder, aspect))

        for token in args.select:
            family = token.split(":", 1)[0]
            if token in strips:
                sweep(token, four)
            elif token == "elongated":
                for along, aspect in elongated:
                    emit(
                        _case(
                            f"elongated-{aspect}",
                            "single-column",
                            aspect,
                            _elongated_strip,
                            along,
                        )
                    )
            elif token == "shell":
                emit(_case("compact-40", "shell", None, _compact_shell))
            elif token == "shellpin":
                emit(_case("compact-pin", "shell", None, _pin_shell))
            elif family in strips and ":" in token:
                sweep(family, (float(token.split(":", 1)[1]),))
            elif token.startswith("elongated:"):
                along = int(token.split(":", 1)[1])
                emit(
                    _case(
                        f"elongated-{dict(elongated)[along]}",
                        "single-column",
                        dict(elongated)[along],
                        _elongated_strip,
                        along,
                    )
                )
            elif token.startswith("work:"):
                spec = token.split(":", 1)[1]
                if spec == "shell":
                    cells = _compact_shell()
                elif spec == "shellpin":
                    cells = _pin_shell()
                elif spec == "graded":
                    cells = _graded_shell()
                elif spec.startswith("four:"):
                    cells = _four_column_strip(float(spec.split(":", 1)[1]))
                elif spec.startswith("single:"):
                    cells = _single_strip(float(spec.split(":", 1)[1]))
                else:
                    raise SystemExit(f"unknown work spec: {spec}")
                emit(_near_work(cells, spec))
            else:
                raise SystemExit(f"unknown select token: {token}")


def _revision():
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
