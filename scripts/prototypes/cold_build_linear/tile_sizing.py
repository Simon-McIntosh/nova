"""Time the production ring kernel at several tile sides for one batch shape.

The plasma-grid solve evaluates a batch of at most 500 packed sections against
the grid's target points in tiles, and the tile side is fixed in the product
adapter. This measures what one batch costs at several sides and where that
cost sits: input preparation, the compiled kernel, the device-to-host
materialisation, and the owner scatter back onto the authored source columns.

    python tile_sizing.py <targets> <sources> <side,side,...> [repeat]

Shapes come from the repository's own hexagonal mesh, sliced to the requested
target count, so the geometry is the family the plasma grid carries. Each side
gets a fresh evaluator, and its first tile is timed separately so the compile
is not read as the steady-state rate.
"""

from __future__ import annotations

import sys
import time

import jax
import numpy as np

from benchmarks.tiled_assembly import hex_mesh
from nova.biot.polygon import pad_batch
from nova.biot.tiledassembly import TilePlan, tile_evaluator


def geometry(n_target: int, n_source: int):
    sections, target_r, target_z = hex_mesh(n_source)
    if len(sections) != n_source:
        raise SystemExit(f"mesh returned {len(sections)} sections, wanted {n_source}")
    target_r = np.asarray(target_r)[:n_target]
    target_z = np.asarray(target_z)[:n_target]
    edge, weight, norm = pad_batch(sections)
    centres = np.column_stack(
        [np.asarray(vertices).mean(axis=0) for vertices in sections]
    )
    reflection_axis = np.full(len(sections), np.nan)
    reflection_partner = np.repeat(
        np.arange(edge.shape[0], dtype=np.intp)[:, None], len(sections), axis=1
    )
    return {
        "target_r": target_r,
        "target_z": target_z,
        "edge": edge,
        "weight": weight,
        "norm": norm,
        "section_centre": centres,
        "authored_centre": centres,
        "reflection_axis": reflection_axis,
        "reflection_partner": reflection_partner,
    }


def measure(n_target: int, n_source: int, side: int, repeat: int) -> dict:
    g = geometry(n_target, n_source)
    target_tile = min(side, n_target)
    source_tile = min(side, n_source)
    plan = TilePlan(target_tile, source_tile, target_tile * source_tile, 16, 48)
    bounds = list(plan.tiles(n_target, n_source))
    evaluate = tile_evaluator(
        plan, batched=True, kernel="moments", edge_count=g["edge"].shape[0]
    )

    def one_tile(rows, columns):
        clock = time.perf_counter()
        prepared = evaluate.prepare(
            g["target_r"][rows],
            g["target_z"][rows],
            g["edge"][:, :, columns],
            g["weight"][:, columns],
            g["norm"][columns],
            g["section_centre"][:, columns],
            g["authored_centre"][:, columns],
            g["reflection_axis"][columns],
            g["reflection_partner"][:, columns],
            synchronize=True,
        )
        prepared_s = time.perf_counter() - clock
        clock = time.perf_counter()
        device = evaluate.launch(prepared)
        jax.block_until_ready(device)
        kernel_s = time.perf_counter() - clock
        clock = time.perf_counter()
        tile_result = evaluate.materialize(device, prepared[0], prepared[1])
        materialize_s = time.perf_counter() - clock
        clock = time.perf_counter()
        owner = np.arange(n_source, dtype=np.intp)[columns]
        reduced = np.zeros((rows.stop - rows.start, n_source))
        for values in tile_result:
            np.add.at(reduced.T, owner, values.T)
        scatter_s = time.perf_counter() - clock
        return prepared_s, kernel_s, materialize_s, scatter_s

    clock = time.perf_counter()
    one_tile(*bounds[0])
    compile_s = time.perf_counter() - clock

    stages = {"prepare": 0.0, "kernel": 0.0, "materialize": 0.0, "scatter": 0.0}
    start = time.perf_counter()
    for _ in range(repeat):
        for rows, columns in bounds:
            prepared_s, kernel_s, materialize_s, scatter_s = one_tile(rows, columns)
            stages["prepare"] += prepared_s
            stages["kernel"] += kernel_s
            stages["materialize"] += materialize_s
            stages["scatter"] += scatter_s
    wall = time.perf_counter() - start

    device = jax.devices()[0]
    stats = device.memory_stats() or {}
    return {
        "side": side,
        "plan": (plan.target_tile, plan.source_tile, plan.block),
        "tiles": len(bounds),
        "repeat": repeat,
        "compile_s": compile_s,
        "wall_s": wall,
        "per_batch_s": wall / repeat,
        "stage_s": {name: value / repeat for name, value in stages.items()},
        "us_per_pair": 1e6 * wall / repeat / (n_target * n_source),
        "device": str(device),
        "peak_bytes": stats.get("peak_bytes_in_pool"),
    }


def main(argv: list[str]) -> int:
    n_target = int(argv[1])
    n_source = int(argv[2])
    sides = [int(item) for item in argv[3].split(",")]
    repeat = int(argv[4]) if len(argv) > 4 else 2
    print(f"SIZING device={jax.devices()} backend={jax.default_backend()}")
    for side in sides:
        row = measure(n_target, n_source, side, repeat)
        stages = ",".join(f"{k}={v:.3f}" for k, v in row["stage_s"].items())
        print(
            f"SIDE {row['side']:4d} block={row['plan'][2]:7d} tiles={row['tiles']:5d} "
            f"batch_s={row['per_batch_s']:8.3f} us_per_pair={row['us_per_pair']:8.2f} "
            f"compile_s={row['compile_s']:8.2f} peak={row['peak_bytes']} {stages}",
            flush=True,
        )
    print("SIZING_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
