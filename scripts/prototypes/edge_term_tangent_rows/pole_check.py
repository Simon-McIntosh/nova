"""Split ``_across_tangent``'s plane reduction into three pieces."""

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

import nova.biot.momentchannel as mc  # noqa: E402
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


def primal(q):
    part = pa._Edge(*q[:3], NODES, xp=jnp, stable_poles=False)
    other = pa._Vertex(*q[:2], *q[2][:2], NODES, residual=True, xp=jnp)
    return part, other


def weight_range():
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
    return weight


def numerator_of(part, other):
    numerator = pa.range_function(
        [-4.0 * part.slope * part.radius * part.radius],
        other.level * part.plane_offset,
        other.level * (part.plane_radius_value + part.radius),
    )
    return pa.product(weight_range(), pa.product(numerator, part.edge_slope_over_radius))


def piece_y(part, other):
    factors, poles, _ = other.channel.split(part.plane_squared)
    return factors[0] * mc._pole_contraction(
        numerator_of(part, other), factors[3], poles[0], poles[2],
        other.moments, False, xp=jnp,
    )


def piece_x(part, other):
    factors, poles, _ = other.channel.split(part.plane_squared)
    return factors[1] * mc._pole_contraction(
        numerator_of(part, other), factors[4], poles[1], poles[3],
        other.moments, True, xp=jnp,
    )


def piece_plain(part, other):
    factors, _, _ = other.channel.split(part.plane_squared)
    return factors[2] * other.plain(numerator_of(part, other))


edge, d_edge = pa._edge_tangent(*p[:3], *t[:3], NODES, xp=jnp)
vertex, d_vertex = pa._vertex_tangent(
    *p[:2], *p[2][:2], *t[:2], *t[2][:2], NODES, residual=True, xp=jnp
)
c = pa._EdgeReductionTangent(edge, d_edge, vertex, d_vertex)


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


term = pa._edge_product(hand_weight(), c.over_plane)
number, d_number = term[0], pa._dense_range(*term, jnp)
factors, d_factors = c.plane[0][0], c.plane[1][0]
poles, d_poles = c.plane[0][1], c.plane[1][1]
plain_value, d_plain_value = mc._contract_tangent(
    mc.across_the_range(number),
    mc._across_the_range_differential(d_number),
    vertex.moments,
    d_vertex["moments"],
)
pole_y, d_pole_y = mc._pole_contraction_tangent(
    number, d_number, factors[3], d_factors[3], poles[0], d_poles[0],
    poles[2], d_poles[2], vertex.moments, d_vertex["moments"], False, xp=jnp,
)  # fmt: skip
pole_x, d_pole_x = mc._pole_contraction_tangent(
    number, d_number, factors[4], d_factors[4], poles[1], d_poles[1],
    poles[3], d_poles[3], vertex.moments, d_vertex["moments"], True, xp=jnp,
)  # fmt: skip


def product_tangent(value, derivative, factor, d_factor):
    return d_factor * value + factor * derivative


HAND = (
    ("plain", factors[2] * plain_value, product_tangent(plain_value, d_plain_value, factors[2], d_factors[2])),
    ("y", factors[0] * pole_y, product_tangent(pole_y, d_pole_y, factors[0], d_factors[0])),
    ("x", factors[1] * pole_x, product_tangent(pole_x, d_pole_x, factors[1], d_factors[1])),
)

for name, value, derivative in HAND:
    selector = {"plain": piece_plain, "y": piece_y, "x": piece_x}[name]
    expected = jax.jvp(lambda q: selector(*primal(q)), (p,), (t,))[1]
    got = np.asarray(derivative)
    reference = np.asarray(expected)
    relative = np.abs(got - reference) / np.maximum(np.abs(reference), 1e-300)
    print(
        f"{name}: value_gap={float(np.max(np.abs(np.asarray(value) - np.asarray(selector(*primal(p)))))):.3e} "
        f"max_relative={np.nanmax(relative):.3e} over={int(np.sum(relative > 1e-9))}",
        flush=True,
    )