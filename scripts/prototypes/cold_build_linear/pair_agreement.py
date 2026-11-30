"""Check that a tile's pair list and a direct call compute the same pairs.

``packed_analytic_moments`` takes its targets and sources as an element-wise
pair list, so a direct call over ``n`` targets and ``n`` sources forms ``n``
pairs, not ``n * n``. A tile gathers its own pair list through ``_pair_blocks``,
which is ``target_tile * source_tile`` entries long. This builds one tile of a
plan, evaluates it through the tile kernel and through one direct call on the
same gathered pair list, and reports the agreement and the per-pair cost of
each, so a comparison of the two routes is a comparison of equal work.

    python pair_agreement.py [side]
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from nova.biot.polygonanalytic import packed_analytic_moments
from nova.biot.tiledassembly import TilePlan, _pair_blocks, tile_evaluator

SIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 40
ROWS = ("Psi", "PsiR", "PsiZ")


def build(n_target: int, n_source: int) -> dict[str, np.ndarray]:
    """Return a hexagonal section collection and its target rows."""
    angle = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.column_stack([0.006 * np.cos(angle), 0.006 * np.sin(angle)])
    centre = np.column_stack(
        [3.0 + 0.02 * np.arange(n_source)] * 2
    ) + np.column_stack([np.zeros(n_source), 0.01 * np.arange(n_source)])
    sections = [ring + offset for offset in centre]
    from nova.biot.polygon import pad_batch

    edge, weight, norm = pad_batch(sections)
    return {
        "target_r": 3.4 + 0.02 * np.arange(n_target),
        "target_z": 0.01 * np.cos(0.02 * np.arange(n_target)),
        "edge": edge,
        "weight": weight,
        "norm": norm,
        "section_centre": np.column_stack(
            [np.asarray(vertices).mean(axis=0) for vertices in sections]
        ),
        "reflection_axis": np.full(n_source, np.nan),
        "reflection_partner": np.repeat(
            np.arange(edge.shape[0], dtype=np.intp)[:, None], n_source, axis=1
        ),
    }


def main() -> int:
    print(f"AGREE device={jax.devices()} backend={jax.default_backend()}", flush=True)
    g = build(SIDE, SIDE)
    plan = TilePlan(SIDE, SIDE, block=SIDE * SIDE, n_panels=16, n_nodes=48)
    evaluate = tile_evaluator(
        plan,
        batched=True,
        kernel="moments",
        precision="float64",
        edge_count=g["edge"].shape[0],
        components=ROWS,
    )
    rows, columns = _pair_blocks(SIDE, SIDE, plan.block)
    pair_rows, pair_columns = rows[0], columns[0]

    def tile_geometry():
        return (
            g["target_r"],
            g["target_z"],
            g["edge"],
            g["weight"],
            g["norm"],
            g["section_centre"],
            g["section_centre"],
            g["reflection_axis"],
            g["reflection_partner"],
        )

    def tiled():
        return evaluate(*tile_geometry())

    def direct():
        return jnp.stack(
            packed_analytic_moments(
                jnp,
                jnp.asarray(g["target_r"])[pair_rows],
                jnp.asarray(g["target_z"])[pair_rows],
                jnp.asarray(g["edge"])[:, :, pair_columns],
                jnp.asarray(g["weight"])[:, pair_columns],
                jnp.asarray(g["norm"])[pair_columns],
                jnp.asarray(g["section_centre"])[:, pair_columns],
                jnp.asarray(g["section_centre"])[:, pair_columns],
                jnp.asarray(g["reflection_axis"])[pair_columns],
                jnp.asarray(g["reflection_partner"])[:, pair_columns],
                components=ROWS,
            )
        )

    direct_compiled = jax.jit(direct)
    result = jnp.stack(tiled())
    direct_result = direct_compiled()
    pairs = pair_rows.size

    def timed(function, repeat: int = 3) -> float:
        jax.block_until_ready(function())
        best = float("inf")
        for _ in range(repeat):
            clock = time.perf_counter()
            jax.block_until_ready(function())
            best = min(best, time.perf_counter() - clock)
        return best

    tiled_s = timed(tiled)
    direct_s = timed(direct_compiled)
    tiled_host = np.asarray(result).reshape(len(ROWS), -1)[:, :pairs]
    direct_host = np.asarray(direct_result).reshape(len(ROWS), -1)[:, :pairs]
    difference = np.abs(tiled_host - direct_host)
    scale = np.maximum(np.abs(direct_host), np.finfo(np.float64).tiny)
    print(
        f"AGREE pairs={pairs} bitwise={bool(np.array_equal(tiled_host, direct_host))} "
        f"max_abs={float(difference.max()):.6e} "
        f"max_rel={float((difference / scale).max()):.6e} "
        f"tiled_us_per_pair={1e6 * tiled_s / pairs:.1f} "
        f"direct_us_per_pair={1e6 * direct_s / pairs:.1f}",
        flush=True,
    )
    print("AGREE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())