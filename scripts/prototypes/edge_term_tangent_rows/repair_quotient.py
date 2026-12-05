"""Test whether the AD division ordering closes the small-corner tangent gap.

Recomputes ``_small_corner_arsinh`` at one sample with candidate quotient rules
patched over ``nova.biot.rangefunction._quotient_tangent`` and prints the gap
against ``jax.jvp`` of the same value call.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))

import jax  # noqa: E402
from jax import numpy as jnp  # noqa: E402

from nova.jax.config import configure_dtypes  # noqa: E402

configure_dtypes()
assert jax.config.jax_enable_x64 is True

import nova.biot.polygonanalytic as pa  # noqa: E402
import nova.biot.rangefunction as rangefunction  # noqa: E402
import test_edge_term_tangents as edge_tests  # noqa: E402

NODES = edge_tests.NODES
_, _, primals, tangents = edge_tests.CASES["edge_terms"]
INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 3582


def pick(tree, index):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf)[index][None], tree)


args, dargs = pick(primals, INDEX), pick(tangents, INDEX)
r, z, edge = args[:3]
d_r, d_z, d_edge = dargs[:3]


def vertex_of(r, z, edge):
    return pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)


def small_value(r, z, edge):
    return pa._small_corner_arsinh(vertex_of(r, z, edge))


reference = jax.jvp(small_value, (r, z, edge), (d_r, d_z, d_edge))
vertex = vertex_of(r, z, edge)
d_vertex = pa._vertex_tangent(
    r, z, *edge[:2], d_r, d_z, *d_edge[:2], NODES, residual=True, xp=jnp
)[1]

original = rangefunction._quotient_tangent
original_local = pa._quotient_tangent


def jax_order(numerator, d_numerator, denominator, d_denominator):
    if d_numerator is None and d_denominator is None:
        return None
    quotient = numerator / denominator
    reciprocal = 1.0 / denominator
    first = None if d_numerator is None else d_numerator / denominator
    second = (
        None
        if d_denominator is None
        else quotient * (d_denominator * reciprocal)
    )
    if first is None:
        return -second
    if second is None:
        return first
    return first - second


def jax_order_local(numerator, d_numerator, denominator, d_denominator):
    return jax_order(numerator, d_numerator, denominator, d_denominator)


def report(label):
    (first, residual), (d_first, d_residual) = pa._small_corner_arsinh(
        vertex, d_vertex
    )
    ad_first, ad_residual = reference[1]
    for name, got, want in (
        ("small_first", d_first, ad_first),
        ("small_residual", d_residual, ad_residual),
    ):
        got, want = np.asarray(got), np.asarray(want)
        print(
            f"  {label} {name}: gap={float(np.ravel(got - want)[0]):+.3e}"
            f" equal={got.tobytes() == want.tobytes()}"
        )


report("current")
rangefunction._quotient_tangent = jax_order
pa._quotient_tangent = jax_order_local
try:
    report("jax_order")
finally:
    rangefunction._quotient_tangent = original
    pa._quotient_tangent = original_local