"""Time a tile plan as one mapped call against one call per tile.

The production solve launches the packed kernel once per tile. Every tile is
independent and they all have the same shape once the last tile is padded, so
the whole plan can be one mapped call. This times both forms over the same plan
and the same pair set and reports the wall of each, so the saving of the launch
count is a measured number rather than an expected one.

    python batched_tiles.py [targets] [sources] [side]
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from flux_share import as_device, geometry
from nova.biot.tiledassembly import MOMENT_ROW_NAMES, TilePlan, tile_evaluator

TARGETS = int(sys.argv[1]) if len(sys.argv) > 1 else 360
SOURCES = int(sys.argv[2]) if len(sys.argv) > 2 else 480
SIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 40


def stack(tiles: list[tuple[slice, slice]]) -> tuple:
    """Return one index array per tile axis, padded to a rectangle."""
    width = max(row.stop - row.start for row, _column in tiles)
    depth = max(column.stop - column.start for _row, column in tiles)
    rows = np.empty((len(tiles), width), dtype=np.intp)
    columns = np.empty((len(tiles), depth), dtype=np.intp)
    for index, (row, column) in enumerate(tiles):
        rows[index] = np.arange(row.start, row.stop)
        columns[index] = np.arange(column.start, column.stop)
    return rows, columns


def main() -> int:
    print(f"BATCHED device={jax.devices()} backend={jax.default_backend()}", flush=True)
    g = geometry(TARGETS, SOURCES, 0.0)
    target_r, target_z, edge, weight, norm = (
        g["target_r"],
        g["target_z"],
        g["edge"],
        g["weight"],
        g["norm"],
    )
    centre, expansion = g["section_centre"], g["expansion_centre"]
    axis, partner = g["reflection_axis"], g["reflection_partner"]
    plan = TilePlan(SIDE, SIDE, block=SIDE * SIDE, n_panels=16, n_nodes=48)
    evaluate = tile_evaluator(
        plan,
        batched=True,
        kernel="moments",
        precision="float64",
        edge_count=edge.shape[0],
        components=MOMENT_ROW_NAMES,
    )
    tiles = list(plan.tiles(TARGETS, SOURCES))
    rows, columns = stack(tiles)

    def per_tile() -> None:
        for row, column in tiles:
            jax.block_until_ready(
                evaluate(
                    target_r[row],
                    target_z[row],
                    edge[:, :, column],
                    weight[:, column],
                    norm[column],
                    centre[:, column],
                    expansion[:, column],
                    axis[column],
                    partner[:, column],
                )
            )

    def gather(index: np.ndarray, source_axis: int) -> jnp.ndarray:
        moved = np.moveaxis(index, source_axis, 0) if source_axis else index
        return jnp.asarray(moved)

    device = as_device(g)
    stacked = (
        device[0][rows],
        device[1][rows],
        gather(device[2][:, :, columns], 2),
        gather(device[3][:, columns], 1),
        gather(device[4][columns], 0),
        gather(device[5][:, columns], 1),
        gather(device[6][:, columns], 1),
        gather(device[7][columns], 0),
        gather(device[8][:, columns], 1),
    )
    batched_evaluate = jax.jit(jax.vmap(evaluate))

    def one_call() -> None:
        jax.block_until_ready(batched_evaluate(*stacked))

    per_tile()
    one_call()
    clock = time.perf_counter()
    per_tile()
    per_tile_s = time.perf_counter() - clock
    clock = time.perf_counter()
    one_call()
    one_call_s = time.perf_counter() - clock
    print(
        f"BATCHED tiles={len(tiles)} pairs={TARGETS * SOURCES} side={SIDE} "
        f"per_tile_s={per_tile_s:.4f} one_call_s={one_call_s:.4f} "
        f"speedup={per_tile_s / one_call_s:.1f}",
        flush=True,
    )
    print("BATCHED_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
