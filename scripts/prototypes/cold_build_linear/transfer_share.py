"""Split one tiled solve between its three per-tile stages.

``TileEvaluator.__call__`` prepares the tile on the host, launches the compiled
kernel and transfers the result back. This times the three stages separately
over a real tile plan and reports each share of the tile loop, so a per-tile wall
that is not kernel work is identified by stage rather than inferred.

    python transfer_share.py [targets] [sources] [side]
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from nova.biot.polygon import pad_batch
from nova.biot.tiledassembly import TilePlan, tile_evaluator

TARGETS = int(sys.argv[1]) if len(sys.argv) > 1 else 367
SOURCES = int(sys.argv[2]) if len(sys.argv) > 2 else 480
SIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 40
ROWS = ("Psi", "PsiR", "PsiZ")


def build() -> dict[str, np.ndarray]:
    """Return a hexagonal section collection and its target rows."""
    angle = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.column_stack([0.006 * np.cos(angle), 0.006 * np.sin(angle)])
    centre = np.column_stack(
        [3.0 + 0.02 * np.arange(SOURCES), 0.01 * np.arange(SOURCES)]
    )
    sections = [ring + offset for offset in centre]
    edge, weight, norm = pad_batch(sections)
    section_centre = np.column_stack(
        [np.asarray(vertices).mean(axis=0) for vertices in sections]
    )
    grid = 0.02 * np.arange(TARGETS)
    return {
        "target_r": 3.4 + 0.02 * grid,
        "target_z": 0.01 * np.cos(grid),
        "edge": edge,
        "weight": weight,
        "norm": norm,
        "section_centre": section_centre,
        "reflection_axis": np.full(len(sections), np.nan),
        "reflection_partner": np.repeat(
            np.arange(edge.shape[0], dtype=np.intp)[:, None], len(sections), axis=1
        ),
    }


def main() -> int:
    print(
        f"TRANSFER device={jax.devices()} backend={jax.default_backend()}", flush=True
    )
    g = build()
    plan = TilePlan(SIDE, SIDE, block=SIDE * SIDE, n_panels=16, n_nodes=48)
    evaluate = tile_evaluator(
        plan,
        batched=True,
        kernel="moments",
        precision="float64",
        edge_count=g["edge"].shape[0],
        components=ROWS,
    )
    tiles = list(plan.tiles(TARGETS, SOURCES))

    def geometry(row, column):
        return (
            jnp.asarray(g["target_r"][row]),
            jnp.asarray(g["target_z"][row]),
            jnp.asarray(g["edge"][:, :, column]),
            jnp.asarray(g["weight"][:, column]),
            jnp.asarray(g["norm"][column]),
            jnp.asarray(g["section_centre"][:, column]),
            jnp.asarray(g["section_centre"][:, column]),
            jnp.asarray(g["reflection_axis"][column]),
            jnp.asarray(g["reflection_partner"][:, column]),
        )

    def stages() -> tuple[float, float, float]:
        prepare = launch = materialize = 0.0
        for row, column in tiles:
            clock = time.perf_counter()
            prepared = evaluate.prepare(*geometry(row, column))
            prepare += time.perf_counter() - clock
            clock = time.perf_counter()
            jax.block_until_ready((result := evaluate.launch(prepared)))
            launch += time.perf_counter() - clock
            clock = time.perf_counter()
            evaluate.materialize(result, prepared[0], prepared[1])
            materialize += time.perf_counter() - clock
        return prepare, launch, materialize

    stages()
    prepare, launch, materialize = stages()
    total = prepare + launch + materialize
    print(
        f"TRANSFER tiles={len(tiles)} pairs={TARGETS * SOURCES} side={SIDE} "
        f"prepare_s={prepare:.3f} launch_s={launch:.3f} "
        f"materialize_s={materialize:.3f} total_s={total:.3f} "
        f"per_tile_ms={1000 * total / len(tiles):.1f}",
        flush=True,
    )
    print("TRANSFER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
