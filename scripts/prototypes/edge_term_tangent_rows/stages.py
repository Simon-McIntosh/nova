"""Name the first sub-expression of an edge term whose hand tangent departs."""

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
FAMILY = sys.argv[1] if len(sys.argv) > 1 else "edge_integrands"
extended, d_extended = edge_tests.CASES[FAMILY][-2:]


def as_tree(tree):
    leaves = []
    for value in tree:
        if isinstance(value, tuple):
            leaves.append(tuple(jnp.asarray(item) for item in value))
        else:
            leaves.append(jnp.asarray(value))
    return tuple(leaves)


p = as_tree(extended)
t = as_tree(d_extended)
edge, d_edge = polygonanalytic._edge_tangent(*p[:3], *t[:3], NODES, xp=jnp)
vertex, d_vertex = polygonanalytic._vertex_tangent(
    *p[:2], *p[2][:2], *t[:2], *t[2][:2], NODES, residual=True, xp=jnp
)
c = polygonanalytic._EdgeReductionTangent(edge, d_edge, vertex, d_vertex)
prod = polygonanalytic._edge_product
scaled = polygonanalytic._edge_scaled
total = polygonanalytic._edge_total
r, b, a, a0, a02 = c.r, c.b, c.a, c.axial, c.squared
one, outer = vertex.one, c.cosine


def primal_parts(q):
    part = polygonanalytic._Edge(*q[:3], NODES, xp=jnp)
    other = polygonanalytic._Vertex(*q[:2], *q[2][:2], NODES, residual=True, xp=jnp)
    return part, other


def gamma_of(part, other):
    return polygonanalytic.range_function(
        [],
        other.level + part.slope * other.offset,
        other.level + part.slope * other.radius_sum,
    )


def second_arsinh(part, other, weight):
    series = polygonanalytic.across_the_range(weight)
    primitive = polygonanalytic.sine_squared_times(
        [0.5 * series[1] + series[3] / 6.0, 0.5 * series[2], series[3] / 3.0]
    )
    plane_derivative = polygonanalytic.product(gamma_of(part, other), part.edge_slope)
    return (
        series[0] * part._second_residual(other)
        + (2.0 * part.slope * part.radius / (part.axial_slope * other.span))
        * other.plain(primitive)
        + (0.5 / (part.axial_slope * other.span))
        * part._across(
            other,
            polygonanalytic.product(primitive, plane_derivative),
            other.split(part.plane_squared),
        )
    )


def arctan_term(part, other, weighting):
    numerator = polygonanalytic.range_function(
        [-4.0 * part.slope * part.radius * part.radius],
        other.level * part.plane_offset,
        other.level * (part.plane_radius_value + part.radius),
    )
    slope_over_radius = polygonanalytic.range_function(
        [],
        -2.0 * other.level + 4.0 * part.slope * part.radius,
        -2.0 * other.level - 4.0 * part.slope * part.radius,
    )
    over_ring = polygonanalytic.product(
        numerator, polygonanalytic._RING_SLOPE_OVER_RADIUS_SQUARED
    )
    over_plane = polygonanalytic.product(numerator, part.edge_slope_over_radius)
    at_zero = 0.5 * np.pi * jnp.sign(other.level * (part.plane_radius_value + part.radius))
    at_half = jnp.where(
        other.parameter_complement > 0.0,
        0.5 * np.pi * jnp.sign(other.level * part.plane_offset),
        -jnp.arctan(part.slope) * other.one,
    )
    primitive = [0.0] + [
        coefficient / (order + 1.0) for order, coefficient in enumerate(weighting)
    ]
    upper = sum(primitive)
    lower = sum(
        coefficient * (-1.0) ** order for order, coefficient in enumerate(primitive)
    )
    boundary = -0.5 * (lower * at_half - upper * at_zero)
    weight = polygonanalytic.range_function([], 0.0, 0.0)
    for coefficient in reversed(primitive):
        weight = polygonanalytic.total(
            polygonanalytic.product(weight, polygonanalytic._VARIABLE),
            polygonanalytic.range_function([], coefficient, coefficient),
        )
    return boundary + (0.25 / other.span) * (
        2.0 * other.plain(polygonanalytic.product(weight, slope_over_radius))
        - part.radius
        * part._across(
            other,
            polygonanalytic.product(weight, over_ring),
            other.ring,
        )
        - part._across(
            other,
            polygonanalytic.product(weight, over_plane),
            other.split(part.plane_squared),
        )
    )


def comparator(name, hand, primal):
    value = primal(p)
    difference = 0.0
    for left, right in zip(
        jax.tree.leaves(hand.value), jax.tree.leaves(value), strict=True
    ):
        left, right = np.asarray(left), np.asarray(right)
        scale = np.maximum(np.abs(right), 1e-300)
        difference = max(difference, float(np.nanmax(np.abs(left - right) / scale)))
    expected = jax.jvp(primal, (p,), (t,))[1]
    predicted = hand.tangent
    error = 0.0
    for left, right in zip(
        jax.tree.leaves(predicted), jax.tree.leaves(expected), strict=True
    ):
        left, right = np.asarray(left), np.asarray(right)
        scale = np.maximum(np.abs(right), 1e-300)
        error = max(error, float(np.nanmax(np.abs(left - right) / scale)))
    print(
        f"{FAMILY} {name}: value_vs_primal={difference:.3e} "
        f"hand_vs_primal_jvp={error:.3e}",
        flush=True,
    )


weight_flux = scaled(
    prod(
        outer,
        total(c.plane_squared, scaled(prod(outer, c.plane_radius), 2.0 * a02 * r)),
    ),
    0.5 / (a02 * a0),
)


def primal_flux_weight(part, other):
    return polygonanalytic.scaled(
        polygonanalytic.product(
            other.cosine,
            polygonanalytic.total(
                part.plane_squared,
                polygonanalytic.scaled(
                    polygonanalytic.product(other.cosine, part.plane_radius),
                    2.0 * part.squared_slope * part.radius,
                ),
            ),
        ),
        0.5 / (part.squared_slope * part.axial_slope),
    )


def primal_flux_root(q):
    part, other = primal_parts(q)
    gamma = gamma_of(part, other)
    return (2.0 * other.span / part.squared_slope) * other.against_root(
        polygonanalytic.product(other.cosine, gamma)
    )


def primal_flux_second(q):
    part, other = primal_parts(q)
    return 4.0 * second_arsinh(part, other, primal_flux_weight(part, other))


def primal_flux_arctan(q):
    part, other = primal_parts(q)
    return -4.0 * part.radius * part.radius * arctan_term(
        part, other, [0.0, 0.0, 1.0]
    )


comparator("flux.root", (2.0 * a / a02) * c.root(prod(outer, c.gamma)), primal_flux_root)
comparator("flux.second", 4.0 * c.second(weight_flux, padded=True), primal_flux_second)
comparator(
    "flux.arctan",
    -4.0 * r * r * c.arctan([0.0 * one, 0.0 * one, one]),
    primal_flux_arctan,
)


STAGES = (
    ("root", (2.0 * a / a02) * c.root(prod(outer, c.gamma)), primal_flux_root),
    ("second", 4.0 * c.second(weight_flux, padded=True), primal_flux_second),
    (
        "arctan",
        -4.0 * r * r * c.arctan([0.0 * one, 0.0 * one, one]),
        primal_flux_arctan,
    ),
)

hands = {}
tangents = {}
for name, hand, primal in STAGES:
    hands[name] = np.asarray(hand.value)
    tangents[name] = {
        "hand": np.asarray(hand.tangent),
        "jvp": np.asarray(jax.jvp(primal, (p,), (t,))[1]),
    }
total = sum(hands.values())
reference = np.asarray(
    jax.jvp(
        lambda q: (
            lambda parts: parts[0].terms(parts[1])[0]
        )(primal_parts(q)),
        (p,),
        (t,),
    )[1]
)


def combined(choice):
    result = sum(tangents[name][choice[name]] for name in tangents)
    return float(np.nanmax(np.abs(result - reference) / np.maximum(np.abs(reference), 1e-300)))


print("all hand:", f"{combined({name: 'hand' for name in tangents}):.3e}", flush=True)
print("all jvp:", f"{combined({name: 'jvp' for name in tangents}):.3e}", flush=True)
for name in tangents:
    choice = {key: ("jvp" if key == name else "hand") for key in tangents}
    print(f"hand except {name} replaced by jvp:", f"{combined(choice):.3e}", flush=True)
