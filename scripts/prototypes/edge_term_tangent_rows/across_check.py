"""Compare ``_EdgeReductionTangent.across`` with jvp of ``_Vertex.across``."""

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
    return tuple(
        tuple(jnp.asarray(item) for item in value)
        if isinstance(value, tuple)
        else jnp.asarray(value)
        for value in tree
    )


p = as_tree(extended)
t = as_tree(d_extended)


def primal(q):
    part = pa._Edge(*q[:3], NODES, xp=jnp)
    other = pa._Vertex(*q[:2], *q[2][:2], NODES, residual=True, xp=jnp)
    return part, other


edge, d_edge = pa._edge_tangent(*p[:3], *t[:3], NODES, xp=jnp)
vertex, d_vertex = pa._vertex_tangent(
    *p[:2], *p[2][:2], *t[:2], *t[2][:2], NODES, residual=True, xp=jnp
)
c = pa._EdgeReductionTangent(edge, d_edge, vertex, d_vertex)


def numerator_parts(part, other):
    """The arctangent weight against the ring denominator's numerator."""
    coefficients = [0.0, 0.0, 1.0]
    primitive = [0.0] + [
        value / (order + 1.0) for order, value in enumerate(coefficients)
    ]
    weight = pa.range_function([], 0.0, 0.0)
    for coefficient in reversed(primitive):
        weight = pa.total(
            pa.product(weight, pa._VARIABLE),
            pa.range_function([], coefficient, coefficient),
        )
    slope_over_radius = pa.range_function(
        [],
        -2.0 * other.level + 4.0 * part.slope * part.radius,
        -2.0 * other.level - 4.0 * part.slope * part.radius,
    )
    numerator = pa.range_function(
        [-4.0 * part.slope * part.radius * part.radius],
        other.level * part.plane_offset,
        other.level * (part.plane_radius_value + part.radius),
    )
    over_plane = pa.product(numerator, part.edge_slope_over_radius)
    return pa.product(weight, slope_over_radius), pa.product(weight, over_plane)


def compare(name, hand, select):
    expected = jax.jvp(
        lambda q: select(*primal(q)),
        (p,),
        (t,),
    )[1]
    value_gap = float(np.max(np.abs(np.asarray(hand.value) - np.asarray(select(*primal(p))))))
    got = np.asarray(hand.tangent)
    reference = np.asarray(expected)
    relative = np.abs(got - reference) / np.maximum(np.abs(reference), 1e-300)
    print(
        f"{name}: value_gap={value_gap:.3e} max_relative={np.nanmax(relative):.3e} "
        f"over_1e-9={int(np.sum(relative > 1e-9))}",
        flush=True,
    )


def hand_weight():
    coefficients = [0.0, 0.0, 1.0]
    primitive = [pa._EdgeScalar(0.0)] + [
        pa._EdgeScalar.lift(value) / (order + 1.0)
        for order, value in enumerate(coefficients)
    ]
    weight = pa._edge_range([], 0.0, 0.0)
    for coefficient in reversed(primitive):
        weight = pa._edge_total(
            pa._edge_product(weight, (pa._VARIABLE, ([], None, None))),
            pa._edge_range([], coefficient, coefficient),
        )
    return weight


term = pa._edge_product(hand_weight(), c.arctan_slope)


def by_ring(part, other):
    return other.across(numerator_parts(part, other)[0], other.ring)


def by_plane(part, other):
    return other.across(
        numerator_parts(part, other)[1], other.split(part.plane_squared)
    )


def by_plain(part, other):
    return other.plain(numerator_parts(part, other)[0])


compare(
    "across_ring",
    c.across(term, (vertex.ring, (*d_vertex["ring"], None))),
    by_ring,
)
compare(
    "across_plane",
    c.across(pa._edge_product(hand_weight(), c.over_plane), c.plane),
    by_plane,
)
compare("plain", c.plain(term), by_plain)