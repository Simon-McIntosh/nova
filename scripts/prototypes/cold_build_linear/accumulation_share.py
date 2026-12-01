"""Split one production-shaped section solve between the kernel and its reduction.

``TiledPolySection._closed_coupling`` does two things per tile: it calls the
compiled packed kernel, and it scatters the tile's rows into the target-by-source
output with ``np.add.at`` over a transposed view. This runs both halves over the
same tile plan at the shape a cold build actually solves and reports each half's
wall, so the dominant share of a solve batch is a measured number rather than an
inferred one.

    python accumulation_share.py [targets] [sources] [side]
"""

from __future__ import annotations

import sys
import time

import jax
import numpy as np

from flux_share import as_device, geometry
from nova.biot.tiledassembly import MOMENT_ROW_NAMES, TilePlan, tile_evaluator

TARGETS = int(sys.argv[1]) if len(sys.argv) > 1 else 367
SOURCES = int(sys.argv[2]) if len(sys.argv) > 2 else 500
SIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 40
COMPONENTS = MOMENT_ROW_NAMES
BLOCK = max(1, (SOURCES + SIDE - 1) // SIDE)
OWNER = np.repeat(np.arange(SOURCES), BLOCK)[:SOURCES]
FRACTION = np.ones(SOURCES)


def kernel_arguments(target_r, target_z, arrays, rows, columns):
    """Return one tile's arguments, gathered from the parent arrays."""
    edge, weight, norm, centre, expansion, axis, partner = arrays
    return (
        target_r[rows],
        target_z[rows],
        edge[:, :, columns],
        weight[:, columns],
        norm[columns],
        centre[:, columns],
        expansion[:, columns],
        axis[columns],
        partner[:, columns],
    )


def main() -> int:
    print(f"SHARE2 device={jax.devices()} backend={jax.default_backend()}", flush=True)
    g = geometry(TARGETS, SOURCES, 0.0)
    arrays = as_device(g)[2:]
    target_r, target_z = g["target_r"], g["target_z"]
    plan = TilePlan(
        target_tile=SIDE,
        source_tile=SIDE,
        block=SIDE * SIDE,
        n_panels=16,
        n_nodes=48,
    )
    evaluate = tile_evaluator(
        plan,
        batched=True,
        kernel="moments",
        precision="float64",
        edge_count=g["edge"].shape[0],
        components=COMPONENTS,
    )
    outputs = np.zeros((len(COMPONENTS), TARGETS, SOURCES), dtype=np.float64)
    tiles = list(plan.tiles(TARGETS, SOURCES))

    def kernel_half() -> None:
        for rows, columns in tiles:
            jax.block_until_ready(
                evaluate(*kernel_arguments(target_r, target_z, arrays, rows, columns))
            )

    def reduction_half(values_by_tile) -> None:
        for (rows, columns), tile in zip(tiles, values_by_tile, strict=True):
            tile_owner = OWNER[columns]
            tile_fraction = FRACTION[columns]
            for result, values in zip(outputs, tile, strict=True):
                reduced = np.zeros((rows.stop - rows.start, SOURCES))
                np.add.at(
                    reduced.T,
                    tile_owner,
                    (values * tile_fraction[np.newaxis, :]).T,
                )
                result[rows] += reduced

    kernel_half()  # warm the compiled shapes
    collected = []
    for rows, columns in tiles:
        tile = evaluate(*kernel_arguments(target_r, target_z, arrays, rows, columns))
        collected.append(tuple(np.asarray(value) for value in tile))

    clock = time.perf_counter()
    kernel_half()
    kernel_s = time.perf_counter() - clock
    clock = time.perf_counter()
    reduction_half(collected)
    reduction_s = time.perf_counter() - clock
    print(
        f"SHARE2 tiles={len(tiles)} pairs={TARGETS * SOURCES} side={SIDE} "
        f"kernel_s={kernel_s:.3f} reduction_s={reduction_s:.3f} "
        f"kernel_share={100 * kernel_s / (kernel_s + reduction_s):.1f}%",
        flush=True,
    )
    print("SHARE2_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
