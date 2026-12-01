"""Measure how the packed section kernel's wall scales with a section's corners.

The tiled route pads every section of a solve to the largest corner count in the
collection, so one detailed contour sets the corner count every pair pays. This
times the same pair set through the tiled route at rising corner counts and
through one direct call, and reports each wall against its corner count, so the
cost of padding to the largest remainder is a measured number.

    python edge_scaling.py [targets] [sources] [side] [corners ...]
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from nova.biot.polygon import pad_batch
from nova.biot.polygonanalytic import packed_analytic_moments
from nova.biot.tiledassembly import TilePlan, tile_evaluator

TARGETS = int(sys.argv[1]) if len(sys.argv) > 1 else 367
SOURCES = int(sys.argv[2]) if len(sys.argv) > 2 else 480
SIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 40
CORNERS = [int(value) for value in sys.argv[4:]] or [6, 20, 60, 200]
ROWS = ("Psi", "PsiR", "PsiZ")


def build(corners: int) -> dict[str, np.ndarray]:
    """Return the packed geometry and targets for one corner count."""
    angle = np.linspace(0.0, 2.0 * np.pi, corners, endpoint=False)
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
        "target_r": 3.4 + grid,
        "target_z": 0.01 * np.cos(grid),
        "edge": edge,
        "weight": weight,
        "norm": norm,
        "section_centre": section_centre,
        "reflection_axis": np.full(len(sections), np.nan),
        "reflection_partner": np.repeat(
            np.arange(edge.shape[0], dtype=np.intp)[:, None], len(sections), axis=1
        ),
        "corners": np.asarray(edge.shape[0]),
    }


def arguments(g: dict[str, np.ndarray]) -> tuple:
    """Return the nine exact-moment kernel arguments as device arrays."""
    keys = (
        "edge",
        "weight",
        "norm",
        "section_centre",
        "section_centre",
        "reflection_axis",
        "reflection_partner",
    )
    return (
        jnp.asarray(g["target_r"]),
        jnp.asarray(g["target_z"]),
        *(jnp.asarray(g[key]) for key in keys),
    )


def main() -> int:
    print(f"EDGE device={jax.devices()} backend={jax.default_backend()}", flush=True)
    direct = jax.jit(
        lambda *a: jnp.stack(packed_analytic_moments(jnp, *a, components=ROWS))
    )
    for corners in CORNERS:
        g = build(corners)
        plan = TilePlan(SIDE, SIDE, block=SIDE * SIDE, n_panels=16, n_nodes=48)
        evaluate = tile_evaluator(
            plan,
            batched=True,
            kernel="moments",
            precision="float64",
            edge_count=int(g["corners"]),
            components=ROWS,
        )
        tiles = list(plan.tiles(TARGETS, SOURCES))

        def tiled() -> None:
            for row, column in tiles:
                jax.block_until_ready(
                    evaluate(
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
                )

        stacked = arguments(g)
        tiled()
        jax.block_until_ready(direct(*stacked))
        clock = time.perf_counter()
        tiled()
        tiled_s = time.perf_counter() - clock
        clock = time.perf_counter()
        jax.block_until_ready(direct(*stacked))
        direct_s = time.perf_counter() - clock
        pairs = TARGETS * SOURCES
        print(
            f"EDGE corners={int(g['corners'])} tiles={len(tiles)} pairs={pairs} "
            f"tiled_s={tiled_s:.3f} direct_s={direct_s:.4f} "
            f"per_pair_tiled_us={1e6 * tiled_s / pairs:.1f} "
            f"per_pair_direct_us={1e6 * direct_s / pairs:.3f}",
            flush=True,
        )
    print("EDGE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
