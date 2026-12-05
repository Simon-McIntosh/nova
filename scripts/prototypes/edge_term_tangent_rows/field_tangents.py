"""Compare the hand tangent of each construction field with its own jvp."""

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


def as_tree(tree):
    out = []
    for value in tree:
        if isinstance(value, tuple):
            out.append(tuple(jnp.asarray(item) for item in value))
        else:
            out.append(jnp.asarray(value))
    return tuple(out)


p = as_tree(extended)
t = as_tree(d_extended)


def relative(got, expected):
    leaves = list(jax.tree.leaves(got))
    truths = list(jax.tree.leaves(expected))
    worst = 0.0
    over = 0
    for left, right in zip(leaves, truths, strict=True):
        left = np.asarray(left)
        right = np.asarray(right)
        error = np.abs(left - right) / np.maximum(np.abs(right), 1e-300)
        worst = max(worst, float(np.nanmax(error)))
        over += int(np.sum(error > 1e-9))
    return worst, over


edge, d_edge = pa._edge_tangent(*p[:3], *t[:3], NODES, xp=jnp)
vertex, d_vertex = pa._vertex_tangent(
    *p[:2], *p[2][:2], *t[:2], *t[2][:2], NODES, residual=True, xp=jnp
)

for name, tangent in d_edge.items():
    print(
        f"edge.{name}:",
        relative(tangent, jax.jvp(lambda q: getattr(pa._Edge(*q[:3], NODES, xp=jnp), name), (p,), (t,))[1]),
        flush=True,
    )

for name, tangent in d_vertex.items():
    if not hasattr(vertex, name):
        print(f"vertex.{name}: no attribute", flush=True)
        continue
    print(
        f"vertex.{name}:",
        relative(tangent, jax.jvp(lambda q: getattr(pa._Vertex(*q[:2], *q[2][:2], NODES, residual=True, xp=jnp), name), (p,), (t,))[1]),
        flush=True,
    )