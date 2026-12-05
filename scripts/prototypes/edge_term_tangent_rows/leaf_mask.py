"""Mask one construction tangent at a time and compare the arctan stage."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))
sys.path.insert(0, str(HERE))

import stages as S  # noqa: E402
import nova.biot.polygonanalytic as pa  # noqa: E402

p = S.p
t = S.t
structure = jax.tree.structure(t)
flat = jax.tree.leaves(t)
print("leaves", len(flat), [np.shape(leaf) for leaf in flat], flush=True)


def hand_for(d_tree):
    edge, d_edge = pa._edge_tangent(*p[:3], *d_tree[:3], S.NODES, xp=jnp)
    vertex, d_vertex = pa._vertex_tangent(
        *p[:2], *p[2][:2], *d_tree[:2], *d_tree[2][:2],
        S.NODES, residual=True, xp=jnp,
    )  # fmt: skip
    c = pa._EdgeReductionTangent(edge, d_edge, vertex, d_vertex)
    return -4.0 * c.r * c.r * c.arctan(
        [0.0 * vertex.one, 0.0 * vertex.one, vertex.one]
    )


def relative(got, expected):
    error = np.abs(np.asarray(got) - np.asarray(expected)) / np.maximum(
        np.abs(np.asarray(expected)), 1e-300
    )
    return float(np.nanmax(error))


def jvp_for(d_tree):
    return jax.jvp(S.primal_flux_arctan, (p,), (d_tree,))[1]


reference = jax.jvp(S.primal_flux_arctan, (p,), (t,))[1]
full = relative(hand_for(t).tangent, reference)
print(f"full: {full:.3e}", flush=True)
for index in range(len(flat)):
    leaves = [
        leaf if place == index else jnp.zeros_like(leaf)
        for place, leaf in enumerate(flat)
    ]
    masked = jax.tree.unflatten(structure, leaves)
    hand = hand_for(masked).tangent
    truth = jvp_for(masked)
    print(f"leaf {index}: relative={relative(hand, truth):.3e}", flush=True)