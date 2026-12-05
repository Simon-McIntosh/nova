"""Localize the ``arsinh_terms`` primal departure between main and the pin."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax.numpy as jnp  # noqa: E402
import nova.biot.polygonanalytic as pa  # noqa: E402
import test_edge_term_tangents as et  # noqa: E402

BASE = et.BASE
BASE_CHANNEL = et.BASE_CHANNEL
NODES = et.NODES
extended = et.CASES["edge_terms"][-2]
radius, height, edge, expansion, target = extended
r, z = jnp.asarray(radius), jnp.asarray(height)
edge = tuple(jnp.asarray(value) for value in edge)

present = pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
base = BASE._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
base.channel.__class__ = BASE_CHANNEL.Channel


def compare(label, left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    if left.ndim == 1:
        left = left[None]
        right = right[None]
    scale = np.abs(right)
    difference = np.abs(left - right)
    relative = np.where(scale > 0.0, difference / np.where(scale > 0.0, scale, 1.0), 0.0)
    exact = left.tobytes() == right.tobytes()
    flat = int(np.argmax(np.nan_to_num(relative, nan=-1.0)))
    where = np.unravel_index(flat, relative.shape)
    print(
        f"{label}: bits={exact} worst={float(np.nanmax(relative)):.3e} "
        f"at={where} present={left[where]!r} base={right[where]!r} "
        f"over1e-9={int(np.sum(relative > 1e-9))}",
        flush=True,
    )


print("samples", np.shape(np.asarray(present.level)), flush=True)
compare("level", present.level, base.level)
compare("offset", present.offset, base.offset)
compare("ring_residual", present.ring_residual, base.ring_residual)
compare("arsinh_terms", np.stack(present.arsinh_terms()), np.stack(base.arsinh_terms()))
compare(
    "corner_arsinh_remainder",
    pa._corner_arsinh_remainder(
        present.radius, present.level, present.offset, NODES, jnp
    ),
    BASE._corner_arsinh_remainder(
        base.radius, base.level, base.offset, NODES, jnp
    ),
)
compare(
    "near band",
    pa._corner_remainder_band(present.radius, present.level, present.offset, jnp),
    BASE._corner_remainder_band(base.radius, base.level, base.offset, jnp),
)
small_present = pa._small_corner_arsinh(present)
small_base = BASE._small_corner_arsinh(base)
compare("small first", small_present[0], small_base[0])
compare("small residual", small_present[1], small_base[1])
compare(
    "small band",
    pa._small_corner_band(present),
    BASE._small_corner_band(base),
)