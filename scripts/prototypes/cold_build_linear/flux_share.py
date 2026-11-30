"""Measure what share of one exact-moment tile the flux rows cost.

The plasma grid consumes only the three conditioned flux rows (Psi, PsiR, PsiZ)
of the nine the section kernel returns. This times a fixed tile of hexagonal
sections twice on one device: once through the three-row conditioning entry
alone and once through the production nine-row entry, for a near and a distant
target set, so the saving of a row-reduced kernel is a measured number rather
than an assumed one.

    python flux_share.py <targets> <sources> [repeat]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

from benchmarks.tiled_assembly import hex_mesh
from nova.biot.polygon import pad_batch
from nova.biot.polygonanalytic import _conditioned_flux_moments, packed_analytic_moments

KEYS = (
    "target_r",
    "target_z",
    "edge",
    "weight",
    "norm",
    "section_centre",
    "expansion_centre",
    "reflection_axis",
    "reflection_partner",
)


def geometry(n_target: int, n_source: int, offset: float) -> dict[str, np.ndarray]:
    sections, target_r, target_z = hex_mesh(n_source)
    if len(sections) != n_source:
        raise SystemExit(f"mesh returned {len(sections)} sections, wanted {n_source}")
    edge, weight, norm = pad_batch(sections)
    centre = np.column_stack([np.asarray(v).mean(axis=0) for v in sections])
    return {
        "target_r": np.asarray(target_r)[:n_target] + offset,
        "target_z": np.asarray(target_z)[:n_target],
        "edge": edge,
        "weight": weight,
        "norm": norm,
        "section_centre": centre,
        "expansion_centre": centre,
        "reflection_axis": np.full(len(sections), np.nan),
        "reflection_partner": np.repeat(
            np.arange(edge.shape[0], dtype=np.intp)[:, None], len(sections), axis=1
        ),
    }


def as_device(g: dict[str, np.ndarray]) -> tuple:
    return tuple(
        jnp.asarray(
            g[key], dtype=jnp.int32 if key == "reflection_partner" else jnp.float64
        )
        for key in KEYS
    )


def timeit(function, arguments, repeat: int) -> tuple[float, float]:
    clock = time.perf_counter()
    out = function(*arguments)
    jax.block_until_ready(out)
    compile_s = time.perf_counter() - clock
    clock = time.perf_counter()
    for _ in range(repeat):
        out = function(*arguments)
    jax.block_until_ready(out)
    return compile_s, (time.perf_counter() - clock) / repeat


def main(argv: list[str]) -> int:
    n_target, n_source = int(argv[1]), int(argv[2])
    repeat = int(argv[3]) if len(argv[3:]) else 5
    print(f"SHARE device={jax.devices()} backend={jax.default_backend()}", flush=True)
    full = jax.jit(lambda *a: jnp.stack(packed_analytic_moments(jnp, *a)))
    flux = jax.jit(lambda *a: jnp.stack(_conditioned_flux_moments(jnp, *a)))
    for label, offset in (("near", 0.0), ("far", 10.0)):
        arguments = as_device(geometry(n_target, n_source, offset))
        conditioned = arguments[:7]
        full_compile, full_s = timeit(full, arguments, repeat)
        flux_compile, flux_s = timeit(flux, conditioned, repeat)
        print(
            f"SHARE {label} pairs={n_target * n_source} "
            f"full_s={full_s:.4f} flux_s={flux_s:.4f} "
            f"share={100 * flux_s / full_s:.1f}% "
            f"full_compile_s={full_compile:.1f} flux_compile_s={flux_compile:.1f}",
            flush=True,
        )
    print("SHARE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
