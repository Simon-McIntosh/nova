"""Time one cold-solve batch through the tiled path and the direct path.

The production solve evaluates a pair space through ``tile_evaluator``: one
compiled call per tile of a fixed plan. The packed reduction itself will take
the same pair set in one call. Both are the same kernel over the same pairs, so
the difference between them is the cost of the tiling: the per-tile dispatch, the
padded block, and the gather that turns a tile's pair index into its columns.

    python tiled_vs_direct.py <targets> <sources> [side]
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp

from flux_share import as_device, geometry
from nova.biot.polygonanalytic import packed_analytic_moments
from nova.biot.tiledassembly import TilePlan, tile_evaluator

TARGETS = int(sys.argv[1]) if len(sys.argv) > 1 else 367
SOURCES = int(sys.argv[2]) if len(sys.argv) > 2 else 500
SIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 40


def timed(function, arguments, repeat: int = 3) -> float:
    """Return one call's wall once warm, with the device result read back."""
    jax.block_until_ready(function(*arguments))
    best = float("inf")
    for _ in range(repeat):
        clock = time.perf_counter()
        result = function(*arguments)
        jax.block_until_ready(result)
        best = min(best, time.perf_counter() - clock)
    return best


def main() -> int:
    print(f"PATH device={jax.devices()} backend={jax.default_backend()}", flush=True)
    if TARGETS != SOURCES:
        raise SystemExit("this comparison needs equal target and source counts")
    g = geometry(TARGETS, SOURCES, 0.0)
    arguments = as_device(g)
    direct = jax.jit(lambda *a: jnp.stack(packed_analytic_moments(jnp, *a)))
    direct_s = timed(direct, arguments)

    target_r, target_z, edge, weight, norm = (
        g["target_r"],
        g["target_z"],
        g["edge"],
        g["weight"],
        g["norm"],
    )
    section_centre = g["section_centre"]
    expansion_centre = g["expansion_centre"]
    axis = g["reflection_axis"]
    partner = g["reflection_partner"]
    target_tile = min(SIDE, target_r.size)
    source_tile = min(SIDE, len(section_centre[0]))
    plan = TilePlan(
        target_tile=target_tile,
        source_tile=source_tile,
        block=target_tile * source_tile,
        n_panels=16,
        n_nodes=48,
    )
    evaluate = tile_evaluator(
        plan,
        batched=True,
        kernel="moments",
        precision="float64",
        edge_count=edge.shape[0],
    )
    counted = [0]

    def tiled() -> float:
        total = 0.0
        count = 0
        for rows, columns in plan.tiles(target_r.size, len(section_centre[0])):
            clock = time.perf_counter()
            result = evaluate(
                target_r[rows],
                target_z[rows],
                edge[:, :, columns],
                weight[:, columns],
                norm[columns],
                section_centre[:, columns],
                expansion_centre[:, columns],
                axis[columns],
                partner[:, columns],
            )
            jax.block_until_ready(result)
            spent.append(time.perf_counter() - clock)
            count += 1
        counted[0] = count
        return total

    spent: list[float] = []
    tiled()  # warm: compile the traced shapes before the measurement
    spent.clear()
    tiled_s = timed(tiled, ())
    ordered = sorted(spent)
    print(
        "TILE first="
        + " ".join(f"{v:.4f}" for v in spent[:5])
        + f" median={ordered[len(ordered) // 2]:.4f} "
        f"max={ordered[-1]:.4f} min={ordered[0]:.4f} "
        f"compile_count={getattr(evaluate, 'compile_count', None)}",
        flush=True,
    )
    print(
        f"PATH direct_s={direct_s:.4f} tiled_s={tiled_s:.4f} "
        f"ratio={tiled_s / direct_s:.2f} tiles={counted[0]} "
        f"pairs={target_r.size * len(section_centre[0])} side={SIDE}",
        flush=True,
    )
    print("PATH_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
