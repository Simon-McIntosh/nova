"""Attribute the edge_terms vertical tangent gap to its three pieces.

Evaluates ``_edge_integrands_tangent``'s vertical assembly piece by piece and
compares each piece with ``jax.jvp`` of the value expression ``_Edge.terms``
uses for that piece.  Prints absolute and relative gaps at the samples given on
the command line (default: the eager worst set).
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
INDEX = [int(value) for value in sys.argv[1:]] or [7011, 7302, 6349]


def pick(tree, index):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf)[index][None], tree)


def hand_pieces(r, z, edge, d_r, d_z, d_edge):
    vertex, d_vertex = pa._vertex_tangent(
        r, z, *edge[:2], d_r, d_z, *d_edge[:2], NODES, residual=True, xp=jnp
    )
    part, d_part = pa._edge_tangent(r, z, edge, d_r, d_z, d_edge, NODES, xp=jnp)
    c = pa._EdgeReductionTangent(part, d_part, vertex, d_vertex)
    s, t = pa._edge_scaled, pa._edge_total
    r_s, b, a, a0, a02, r1 = c.r, c.b, c.a, c.axial, c.squared, c.r1
    one, outer = vertex.one, c.cosine
    second = c.second(
        s(
            t(c.constant(b * b * r1), s(outer, -(2.0 * a02 - 1.0) * r)),
            1.0 / (a02 * a0),
        ),
        padded=True,
    )
    arctan = c.arctan([one])
    root = pa._EdgeScalar(vertex.root_moments[0], d_vertex["root_moments"][0])
    pieces = (
        4.0 * second,
        -4.0 * r_s * arctan,
        -(4.0 * b / a02) * a * root,
    )
    return vertex, pieces


def value_pieces(r, z, edge):
    vertex = pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
    back = pa._Edge(r, z, edge, NODES, xp=jnp)
    xp = back.xp
    one = vertex.one
    a, a0, a02 = vertex.span, back.axial_slope, back.squared_slope
    b1, r1, r_s = back.slope, back.plane_radius_value, back.radius
    plane_squared = back.plane_squared
    plane_offset = back.plane_offset
    plane = vertex.split(plane_squared)
    plane_residual = back._second_residual(vertex)
    gamma = pa.range_function(
        [], vertex.level + b1 * vertex.offset, vertex.level + b1 * vertex.radius_sum
    )
    arctan_numerator = pa.range_function(
        [-4.0 * b1 * r_s * r_s], vertex.level * plane_offset, vertex.level * (r1 + r_s)
    )
    arctan_slope_over_radius = pa.range_function(
        [], -2.0 * vertex.level + 4.0 * b1 * r_s, -2.0 * vertex.level - 4.0 * b1 * r_s
    )
    plane_derivative = pa.product(gamma, back.edge_slope)
    over_ring = pa.product(arctan_numerator, pa._RING_SLOPE_OVER_RADIUS_SQUARED)
    over_plane = pa.product(arctan_numerator, back.edge_slope_over_radius)

    def against_second_arsinh(build):
        weight = pa.across_the_range(build()) + [0.0 * one] * 4
        mean = weight[0]
        core = pa.sine_squared_times(
            [
                0.5 * weight[1] + weight[3] / 6.0,
                0.5 * weight[2],
                weight[3] / 3.0,
            ]
        )
        return (
            mean * plane_residual
            + (2.0 * b1 * r_s / (a0 * a)) * vertex.plain(core)
            + (0.5 / (a0 * a))
            * back._across(vertex, pa.product(core, plane_derivative), plane)
        )

    at_zero = 0.5 * np.pi * xp.sign(vertex.level * (r1 + r_s))
    at_half = xp.where(
        vertex.parameter_complement > 0.0,
        0.5 * np.pi * xp.sign(vertex.level * plane_offset),
        -xp.arctan(b1) * one,
    )

    def against_arctan(weighting):
        primitive = [0.0] + [
            coefficient / (order + 1.0)
            for order, coefficient in enumerate(weighting)
        ]
        upper = sum(primitive)
        lower = sum(
            coefficient * (-1.0) ** order
            for order, coefficient in enumerate(primitive)
        )
        boundary = -0.5 * (lower * at_half - upper * at_zero)
        weight = pa.range_function([], 0.0, 0.0)
        for coefficient in reversed(primitive):
            weight = pa.total(
                pa.product(weight, pa._VARIABLE),
                pa.range_function([], coefficient, coefficient),
            )
        return boundary + (0.25 / a) * (
            2.0 * vertex.plain(pa.product(weight, arctan_slope_over_radius))
            - r_s
            * back._across(
                vertex,
                pa.product(weight, over_ring),
                vertex.ring,
                end_factors=(
                    -4.0 * plane_offset * weight[1],
                    4.0 * (r1 + r_s) * weight[2],
                ),
            )
            - back._across(
                vertex,
                pa.product(weight, over_plane),
                plane,
                end_factors=(
                    vertex.level * back.edge_slope_over_radius[1] * weight[1],
                    vertex.level * back.edge_slope_over_radius[2] * weight[2],
                ),
            )
        )

    second = against_second_arsinh(
        lambda: pa.scaled(
            pa.total(
                pa.range_function([], b1 * b1 * r1 * one, b1 * b1 * r1 * one),
                pa.scaled(vertex.cosine, -(2.0 * a02 - 1.0) * r_s),
            ),
            1.0 / (a02 * a0),
        )
    )
    arctan = against_arctan([one])
    root = vertex.root_moments[0]
    return (
        4.0 * second,
        -4.0 * r_s * arctan,
        -(4.0 * b1 / a02) * a * root,
    )


hand_program = jax.jit(hand_pieces)
value_jvp = jax.jit(lambda a, d: jax.jvp(value_pieces, a, d))
NAMES = ("second", "arctan", "root")

for index in INDEX:
    args, dargs = pick(primals, index), pick(tangents, index)
    r, z, edge = args[:3]
    d_r, d_z, d_edge = dargs[:3]
    _, pieces = hand_program(r, z, edge, d_r, d_z, d_edge)
    _, reference = value_jvp((r, z, edge), (d_r, d_z, d_edge))
    print(f"--- sample {index}")
    for name, piece, ref in zip(NAMES, pieces, reference, strict=True):
        got, want = np.asarray(piece.tangent), np.asarray(ref)
        scale = np.maximum(np.abs(want), 1e-300)
        gap = float(got - want)
        rel = float(np.max(np.abs(got - want) / scale))
        print(
            f"  {name}: hand={float(got):+.15e} ad={float(want):+.15e}"
            f" gap={gap:+.3e} rel={rel:.3e}"
        )
    print(flush=True)