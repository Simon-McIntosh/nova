"""Measure how much of an exact-section solve pays the near-field rule.

The packed reduction selects its quadrature rule per bounded chunk of pairs:
a chunk pays the 8192-node near-field rule when any pair in it is within four
section extents of the section centre, and the 144-node far rule otherwise.
This reads the same predicate over the pairs the machine actually solves and
reports the pairs that are truly near, and the share of pairs that pay the
near rule at each chunk width, so the cost of the granularity is a measured
number rather than an assumed one.

    python near_share.py [tiles]
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import numpy as np

import nova.biot.tiledassembly as tiledassembly

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
CASES = sys.argv[2] if len(sys.argv) > 2 else "mastu"
OUT = (
    Path(sys.argv[3])
    if len(sys.argv) > 3
    else REPO / "scripts/prototypes/cold_build_linear"
)

NEAR_NODES = 64 * 128
FAR_NODES = 12 * 12
WIDTHS = (1, 4, 32, 128, 512)
TILES = int(os.environ.get("NEAR_TILES", "20"))

_original = tiledassembly.tile_evaluator
_SEEN: list[tuple[int, float, dict[int, float]]] = []


def share(near: np.ndarray, width: int) -> float:
    """Return the share of pairs that pay the near rule at one chunk width."""
    flat = near.reshape(-1)
    count = -(-flat.size // width)
    padded = np.zeros(count * width, dtype=bool)
    padded[: flat.size] = flat
    group = padded.reshape(count, width).any(axis=1)
    return float(group.repeat(width)[: flat.size].mean())


def statistics(label: str, target_r, target_z, edge, weight, centre) -> None:
    """Report the near-field shares of one tile."""
    radius = np.asarray(target_r, dtype=np.float64).reshape(-1)
    height = np.asarray(target_z, dtype=np.float64).reshape(-1)
    centre = np.asarray(centre, dtype=np.float64)
    n_source = centre.shape[1]
    edge = np.asarray(edge, dtype=np.float64).reshape(-1, 4, n_source)
    weight = np.asarray(weight, dtype=np.float64).reshape(-1, n_source)
    present = ~np.signbit(weight)
    corner = (edge[:, 0] - centre[0]) ** 2 + (edge[:, 1] - centre[1]) ** 2
    extent = np.max(np.where(present, corner, 0.0), axis=0)
    distance = (radius[:, None] - centre[0][None, :]) ** 2 + (
        height[:, None] - centre[1][None, :]
    ) ** 2
    near = (distance < 16.0 * extent[None, :]) & present[None, :]
    shares = {width: share(near, width) for width in WIDTHS}
    _SEEN.append((near.size, float(near.mean()), shares))
    print(
        f"NEAR {label} pairs={near.size} near={float(near.mean()):.4f} "
        f"edges={edge.shape[0]} targets={radius.size} "
        + " ".join(f"width{width}={shares[width]:.4f}" for width in WIDTHS),
        flush=True,
    )


def report() -> None:
    total = sum(pairs for pairs, _near, _shares in _SEEN)
    near = sum(pairs * near for pairs, near, _shares in _SEEN) / total
    print(f"NEAR_SUMMARY tiles={len(_SEEN)} pairs={total} near={near:.4f}", flush=True)
    for width in WIDTHS:
        paid = sum(pairs * shares[width] for pairs, _near, shares in _SEEN) / total
        weighed = paid * NEAR_NODES + (1.0 - paid) * FAR_NODES
        print(
            f"NEAR_WIDTH width={width} near_paid={paid:.4f} "
            f"node_share={weighed / NEAR_NODES:.4f}",
            flush=True,
        )


def probe(*args, **kwargs):
    evaluate = _original(*args, **kwargs)

    def counted(target_r, target_z, edge, weight, _norm, centre, *_rest):
        if len(_SEEN) < TILES:
            statistics(f"tile{len(_SEEN)}", target_r, target_z, edge, weight, centre)
        return evaluate(target_r, target_z, edge, weight, _norm, centre, *_rest)

    def finish(*call_args, **call_kwargs):
        result = counted(*call_args, **call_kwargs)
        if len(_SEEN) >= TILES:
            report()
            raise SystemExit(0)
        return result

    return finish


tiledassembly.tile_evaluator = probe

driver = REPO / "scripts/prototypes/fit_inside_iteration/run.py"
sys.argv = [
    str(driver),
    "--cases",
    CASES,
    "--output",
    str(OUT / "near-driver-output"),
    "--figures",
    str(OUT / "near-driver-figures"),
    "--max-passes",
    "1",
]
try:
    runpy.run_path(str(driver), run_name="__main__")
except SystemExit as stop:
    if stop.code not in (None, 0):
        print(f"NEAR driver_exit={stop.code}", flush=True)
    else:
        raise
print("NEAR_DONE", flush=True)
