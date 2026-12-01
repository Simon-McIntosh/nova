"""Compare the reference pair loop with the array path on a mixed near set.

The reference path chooses the axis rule once per pair; the array path chunks
its pairs and must choose one rule per chunk. This builds a population with a
minority of nearby pairs scattered through it and reports whether the array
path reproduces the reference bit for bit, together with the per-pair cost of
each, so the chunk rule's effect is a measured number.

    python near_rule_agreement.py [pairs] [near] [corners]
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from nova.biot.polygon import pad_batch
from nova.biot.polygonanalytic import packed_analytic_moments

PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000
NEAR = int(sys.argv[2]) if len(sys.argv) > 2 else 40
CORNERS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
ROWS = ("Psi", "PsiR", "PsiZ")


def build() -> dict[str, np.ndarray]:
    """Return a pair population with a scattered near minority."""
    angle = np.linspace(0.0, 2.0 * np.pi, CORNERS, endpoint=False)
    ring = np.column_stack([0.006 * np.cos(angle), 0.006 * np.sin(angle)])
    spacing = 0.05
    path = np.column_stack(
        [3.0 + spacing * np.arange(PAIRS), spacing * np.arange(PAIRS) % 1.7]
    )
    sections = [ring + offset for offset in path]
    edge, weight, norm = pad_batch(sections)
    centre = np.asarray([vertices.mean(axis=0) for vertices in sections])
    chosen = np.linspace(0, PAIRS - 1, NEAR).astype(np.intp)
    target_r = centre[:, 0] + 2.0
    target_z = centre[:, 1] + 3.0
    target_r[chosen] = centre[chosen, 0] + 0.004
    target_z[chosen] = centre[chosen, 1] + 0.003
    return {
        "target_r": target_r,
        "target_z": target_z,
        "edge": edge,
        "weight": weight,
        "norm": norm,
        "centre": np.ascontiguousarray(centre.T),
        "reflection_axis": np.full(PAIRS, np.nan),
        "reflection_partner": np.broadcast_to(
            np.arange(CORNERS, dtype=np.intp)[:, None], (CORNERS, PAIRS)
        ).copy(),
    }


def arguments(g: dict[str, np.ndarray], xp) -> tuple:
    """Return the nine kernel arguments in the namespace ``xp``."""
    keys = (
        "edge",
        "weight",
        "norm",
        "centre",
        "centre",
        "reflection_axis",
        "reflection_partner",
    )
    return (
        xp.asarray(g["target_r"]),
        xp.asarray(g["target_z"]),
        *(xp.asarray(g[key]) for key in keys),
    )


def main() -> int:
    g = build()
    reference = np.stack(
        packed_analytic_moments(np, *arguments(g, np), components=ROWS)
    )
    compiled = jax.jit(
        lambda *a: jnp.stack(packed_analytic_moments(jnp, *a, components=ROWS))
    )
    stacked = tuple(jnp.asarray(a) for a in arguments(g, np))
    jax.block_until_ready(compiled(*stacked))
    clock = time.perf_counter()
    for _ in range(3):
        device = np.asarray(compiled(*stacked))
    device_s = (time.perf_counter() - clock) / 3
    difference = np.abs(device - reference)
    scale = np.maximum(np.abs(reference), np.finfo(np.float64).tiny)
    if len(sys.argv) > 4:
        np.save(sys.argv[4], device)
    print(
        f"NEARRULE pairs={PAIRS} near={NEAR} corners={CORNERS} "
        f"bitwise={bool(np.array_equal(device, reference))} "
        f"max_abs={float(difference.max()):.3e} "
        f"max_rel={float((difference / scale).max()):.3e} "
        f"device_us_per_pair={1e6 * device_s / PAIRS:.2f}",
        flush=True,
    )
    print("NEARRULE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
