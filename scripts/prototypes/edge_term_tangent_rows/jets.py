"""Check every tangent jet entry against jax-free jvp of the primal quantity."""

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

import nova.biot.polygonanalytic as polygonanalytic  # noqa: E402
import test_edge_term_tangents as edge_tests  # noqa: E402

NODES = edge_tests.NODES
extended, d_extended = edge_tests.CASES["edge_integrands"][-2:]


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
edge, d_edge = polygonanalytic._edge_tangent(*p[:3], *t[:3], NODES, xp=jnp)
vertex, d_vertex = polygonanalytic._vertex_tangent(
    *p[:2], *p[2][:2], *t[:2], *t[2][:2], NODES, residual=True, xp=jnp
)


def parts(q):
    part = polygonanalytic._Edge(*q[:3], NODES, xp=jnp)
    other = polygonanalytic._Vertex(*q[:2], *q[2][:2], NODES, residual=True, xp=jnp)
    return part, other


def report(name, got, expected):
    worst = 0.0
    over = 0
    largest = 0.0
    for left, right in zip(
        jax.tree.leaves(got), jax.tree.leaves(expected), strict=True
    ):
        left = np.asarray(left)
        right = np.asarray(right)
        scale = np.maximum(np.abs(right), 1e-300)
        relative = np.abs(left - right) / scale
        worst = max(worst, float(np.nanmax(relative)))
        over += int(np.sum(relative > 1e-9))
        largest = max(largest, float(np.nanmax(np.abs(right))))
    print(
        f"{name}: max_relative={worst:.3e} "
        f"over_1e-9={over} largest_reference={largest:.3e}",
        flush=True,
    )


for key in d_edge:
    expected = jax.jvp(lambda q, k=key: getattr(parts(q)[0], k), (p,), (t,))[1]
    report(f"d_edge[{key}]", d_edge[key], expected)
for key in d_vertex:
    expected = jax.jvp(lambda q, k=key: getattr(parts(q)[1], k), (p,), (t,))[1]
    report(f"d_vertex[{key}]", d_vertex[key], expected)