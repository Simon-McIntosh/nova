"""Name the branch and the sub-expression behind the arsinh tangent gap.

Runs eagerly at one sample (small graphs only), prints which branch the sample
sits in, and compares each hand tangent with ``jax.jvp`` of its value call.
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
import test_edge_term_tangents as edge_tests  # noqa: E402

NODES = edge_tests.NODES
_, _, primals, tangents = edge_tests.CASES["edge_terms"]
INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 3582


def pick(tree, index):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf)[index][None], tree)


def vertex_of(r, z, edge):
    return pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)


args, dargs = pick(primals, INDEX), pick(tangents, INDEX)
r, z, edge = args[:3]
d_r, d_z, d_edge = dargs[:3]
vertex = vertex_of(r, z, edge)
d_vertex = pa._vertex_tangent(
    r, z, *edge[:2], d_r, d_z, *d_edge[:2], NODES, residual=True, xp=jnp
)[1]

near = pa._corner_remainder_band(vertex.radius, vertex.level, vertex.offset, jnp)
small = pa._small_corner_band(vertex)
print(f"sample {INDEX}: near={bool(np.ravel(near)[0])} small={bool(np.ravel(small)[0])}")
print(
    "level=%.17e offset=%.17e radius=%.17e ring_residual=%.17e"
    % (
        float(np.ravel(vertex.level)[0]),
        float(np.ravel(vertex.offset)[0]),
        float(np.ravel(vertex.radius)[0]),
        float(np.ravel(vertex.ring_residual)[0]),
    )
)


def compare(name, hand, ad):
    got, want = np.asarray(hand), np.asarray(ad)
    scale = np.maximum(np.abs(want), 1e-300)
    print(
        f"  {name}: hand={float(np.ravel(got)[0]):+.17e}"
        f" ad={float(np.ravel(want)[0]):+.17e}"
        f" gap={float(np.ravel(got - want)[0]):+.3e}"
        f" rel={float(np.max(np.abs(got - want) / scale)):.3e}"
    )


# the corner remainder and its tangent
value_remainder = pa._corner_arsinh_remainder(
    vertex.radius, vertex.level, vertex.offset, vertex.nodes, jnp
)
hand_remainder = pa._corner_arsinh_remainder_tangent(vertex, d_vertex)


def remainder_value(r, z, edge):
    vertex = vertex_of(r, z, edge)
    return pa._corner_arsinh_remainder(
        vertex.radius, vertex.level, vertex.offset, vertex.nodes, jnp
    )


ad_remainder = jax.jvp(remainder_value, (r, z, edge), (d_r, d_z, d_edge))[1]
compare("corner_remainder", hand_remainder, ad_remainder)

# the small-corner pair
(small_first, small_residual), (d_small_first, d_small_residual) = (
    pa._small_corner_arsinh(vertex, d_vertex)
)


def small_value(r, z, edge):
    vertex = vertex_of(r, z, edge)
    return pa._small_corner_arsinh(vertex)


ad_first, ad_residual = jax.jvp(small_value, (r, z, edge), (d_r, d_z, d_edge))[1]
compare("small_first", d_small_first, ad_first)
compare("small_residual", d_small_residual, ad_residual)

# the ring split and the across reduction feeding `first`
ratio, d_ratio = pa._ring_ratio_tangent(vertex, d_vertex, 0.5)
inner, d_inner = pa._ring_core_tangent(vertex, d_vertex)
cosine = vertex.cosine
d_cosine = d_vertex["cosine"]
core, d_core = pa._product_range_tangent(cosine, d_cosine, inner, d_inner)
core, d_core = pa._scaled_tangent(core, d_core, -1.0, None)
series, d_series = pa._across_the_range_tangent(core, d_core)
numerator, d_numerator = pa._sine_squared_times_tangent(series, d_series)
across, d_across = pa._vertex_across_tangent(vertex, d_vertex, numerator, d_numerator)


def across_value(r, z, edge):
    vertex = vertex_of(r, z, edge)
    inner = pa.product(
        vertex.cosine,
        pa.total(
            vertex.ring_squared,
            pa.scaled(pa.product(vertex.edge_radius, vertex.cosine), -vertex.radius),
        ),
    )
    core = pa.scaled(inner, -1.0)
    return vertex.across(
        pa.sine_squared_times(pa.across_the_range(core)), vertex.ring
    )


ad_across = jax.jvp(across_value, (r, z, edge), (d_r, d_z, d_edge))[1]
compare("ring_across", d_across, ad_across)
compare("ring_ratio", d_ratio, jax.jvp(
    lambda r, z, e: vertex_of(r, z, e).span,
    (r, z, edge), (d_r, d_z, d_edge))[1] * 0.0 + d_ratio)