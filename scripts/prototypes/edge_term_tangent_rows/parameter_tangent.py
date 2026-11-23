"""Compare the hand tangent of ``_Vertex.parameter`` with its jvp."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))

from nova.jax.config import configure_dtypes

configure_dtypes()
assert jax.config.jax_enable_x64 is True

import nova.biot.polygonanalytic as pa  # noqa: E402
import test_edge_term_tangents as et  # noqa: E402

NODES = et.NODES
extended, d_extended = et.CASES["edge_integrands"][-2:]
radius, height, edge, expansion, target = extended
d_radius, d_height, d_edge, d_expansion, d_target = d_extended
radius = jnp.asarray(radius)
height = jnp.asarray(height)
edge = tuple(jnp.asarray(value) for value in edge)
d_radius = jnp.asarray(d_radius)
d_height = jnp.asarray(d_height)
d_edge = tuple(jnp.asarray(value) for value in d_edge)


def vertex_of(r, z, corner_r, corner_z):
    return pa._Vertex(r, z, corner_r, corner_z, NODES, residual=True, xp=jnp)


hand = pa._vertex_tangent(
    radius, height, edge[0], edge[1],
    d_radius, d_height, d_edge[0], d_edge[1],
    NODES, residual=True, xp=jnp,
)  # fmt: skip
truth = jax.jvp(
    lambda r, z, corner_r, corner_z: vertex_of(r, z, corner_r, corner_z).parameter,
    (radius, height, edge[0], edge[1]),
    (d_radius, d_height, d_edge[0], d_edge[1]),
)[1]
got = np.asarray(hand[1]["parameter"])
want = np.asarray(truth)
error = np.abs(got - want) / np.maximum(np.abs(want), 1e-300)
worst = int(np.argmax(np.nan_to_num(error, nan=-1.0)))
print(
    f"worst index {worst} hand {got[worst]:.17e} jvp {want[worst]:.17e} "
    f"relative {error[worst]:.3e} over1e-9 {int(np.sum(error > 1e-9))}",
    flush=True,
)
vertex = vertex_of(radius, height, edge[0], edge[1])
parameter = np.asarray(vertex.parameter)
a2 = np.asarray(vertex.span) ** 2
rp = np.asarray(vertex.offset) + np.asarray(radius)
print(
    "value check",
    float(np.max(np.abs(parameter - 4.0 * np.asarray(radius) * rp / a2))),
    flush=True,
)
print(
    "sample",
    float(parameter[worst]),
    float(a2[worst]),
    float(rp[worst]),
    float(np.asarray(radius)[worst]),
    float(np.asarray(vertex.level)[worst]),
    flush=True,
)