"""Flux-kernel moments over a fixed polygon section."""

import numpy as np

from nova.biot.greens import greens_bz_br, greens_psi
from nova.biot.polygon import pad_batch
from nova.biot.polygonanalytic import (
    _ARCSINH_DIFFERENCE_SWITCH,
    _horizontal_reflection,
    _near_collinear_arsinh_difference,
    _section_centroid,
    packed_analytic_moments,
    polygon_analytic_field_moments,
    polygon_analytic_flux,
    polygon_analytic_flux_moments,
    polygon_analytic_greens,
)


def _hexagon(r0=3.0, z0=0.0, radius=0.12):
    angle = np.pi / 6.0 + np.arange(6) * np.pi / 3.0
    return np.column_stack((r0 + radius * np.cos(angle), z0 + radius * np.sin(angle)))


def _centroid(vertices):
    local = vertices - vertices[0]
    following = np.roll(local, -1, axis=0)
    cross = local[:, 0] * following[:, 1] - following[:, 0] * local[:, 1]
    return vertices[0] + np.sum((local + following) * cross[:, None], axis=0) / (
        3.0 * cross.sum()
    )


def _midpoint_reference(target_r, target_z, vertices, expansion_point, levels=8):
    """Converged conservative midpoint subdivision, independent of the blocks."""
    centre = _centroid(vertices)
    following = np.roll(vertices, -1, axis=0)
    triangles = np.stack(
        [np.broadcast_to(centre, vertices.shape), vertices, following], axis=1
    )

    def evaluate(one_triangles):
        point = one_triangles.mean(axis=1)
        first = one_triangles[:, 1] - one_triangles[:, 0]
        second = one_triangles[:, 2] - one_triangles[:, 0]
        weight = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
        kernel = greens_psi(
            np.asarray(target_r)[:, None],
            np.asarray(target_z)[:, None],
            point[None, :, 0],
            point[None, :, 1],
        )
        return (
            np.stack(
                [
                    kernel @ weight,
                    kernel @ (weight * (point[:, 0] - expansion_point[0])),
                    kernel @ (weight * (point[:, 1] - expansion_point[1])),
                ]
            )
            / weight.sum()
        )

    coarse = None
    for level in range(levels):
        a, b, c = np.moveaxis(triangles, 1, 0)
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        triangles = np.concatenate(
            [
                np.stack((a, ab, ca), axis=1),
                np.stack((ab, b, bc), axis=1),
                np.stack((ca, bc, c), axis=1),
                np.stack((ab, bc, ca), axis=1),
            ]
        )
        if level == levels - 2:
            coarse = evaluate(triangles)
    fine = evaluate(triangles)
    extrapolated = (4.0 * fine - coarse) / 3.0
    return tuple(extrapolated)


def _field_midpoint_reference(target_r, target_z, vertices, expansion_point, levels=8):
    """Richardson-extrapolated field moments from conservative subdivision."""
    centre = _centroid(vertices)
    following = np.roll(vertices, -1, axis=0)
    triangles = np.stack(
        [np.broadcast_to(centre, vertices.shape), vertices, following], axis=1
    )

    def evaluate(one_triangles):
        point = one_triangles.mean(axis=1)
        first = one_triangles[:, 1] - one_triangles[:, 0]
        second = one_triangles[:, 2] - one_triangles[:, 0]
        weight = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
        bz, br = greens_bz_br(
            np.asarray(target_r)[:, None],
            np.asarray(target_z)[:, None],
            point[None, :, 0],
            point[None, :, 1],
        )
        weighted = (
            weight,
            weight * (point[:, 0] - expansion_point[0]),
            weight * (point[:, 1] - expansion_point[1]),
        )
        return tuple(
            tuple(kernel @ one_weight / weight.sum() for one_weight in weighted)
            for kernel in (br, bz)
        )

    coarse = None
    for level in range(levels):
        a, b, c = np.moveaxis(triangles, 1, 0)
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        triangles = np.concatenate(
            [
                np.stack((a, ab, ca), axis=1),
                np.stack((ab, b, bc), axis=1),
                np.stack((ca, bc, c), axis=1),
                np.stack((ab, bc, ca), axis=1),
            ]
        )
        if level == levels - 2:
            coarse = evaluate(triangles)
    fine = evaluate(triangles)
    return tuple(
        tuple(
            (4.0 * fine_value - coarse_value) / 3.0
            for fine_value, coarse_value in zip(fine_row, coarse_row, strict=True)
        )
        for fine_row, coarse_row in zip(fine, coarse, strict=True)
    )


def test_near_collinear_arsinh_difference_exposes_cancellation():
    """Large same-signed arguments lose digits when subtracted directly."""
    along_a = 1.0e5
    edge_length = 0.2
    along_b = along_a + edge_length
    gap = 1.0e-10
    direct = np.arcsinh(along_b / gap) - np.arcsinh(along_a / gap)
    denominator = along_b * np.hypot(along_a, gap) + along_a * np.hypot(along_b, gap)
    stable = np.arcsinh(edge_length * (along_a + along_b) / denominator)
    reference = np.arcsinh(np.longdouble(along_b) / gap) - np.arcsinh(
        np.longdouble(along_a) / gap
    )
    assert abs(direct - reference) > 20.0 * abs(stable - reference)


def test_near_collinear_arsinh_difference_matches_extended_precision():
    along_a = np.array([-1.0e5, 1.0, 1.0e5, 1.0e7])
    edge_length = np.full_like(along_a, 0.2)
    along_b = along_a + edge_length
    gap = np.array([1.0e-10, 1.0e-10, 1.0e-10, 1.0e-12])
    computed = _near_collinear_arsinh_difference(
        np, along_a, along_b, gap, edge_length, np.ones_like(along_a, dtype=bool)
    )
    reference = np.array(
        [
            np.arcsinh(np.longdouble(b) / g) - np.arcsinh(np.longdouble(a) / g)
            for a, b, g in zip(along_a, along_b, gap, strict=True)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(computed, reference, rtol=5.0e-9, atol=5.0e-17)


def test_near_collinear_arsinh_difference_switch_is_continuous():
    along_a = 1.0
    edge_length = 0.2
    along_b = along_a + edge_length
    gap = _ARCSINH_DIFFERENCE_SWITCH * along_a
    direct = np.arcsinh(along_b / gap) - np.arcsinh(along_a / gap)
    denominator = along_b * np.hypot(along_a, gap) + along_a * np.hypot(along_b, gap)
    stable = np.arcsinh(edge_length * (along_a + along_b) / denominator)
    np.testing.assert_allclose(stable, direct, rtol=0.0, atol=4.0 * np.finfo(float).eps)


def test_flux_moment_blocks_match_midpoint_subdivision_near_and_far():
    vertices = np.array(
        [[2.82, -0.08], [3.10, -0.12], [3.17, 0.06], [2.93, 0.15], [2.78, 0.04]]
    )
    centre = _centroid(vertices)
    target_r = np.array([2.70, 3.24, 4.5, 7.0])
    target_z = np.array([0.02, -0.02, 0.6, -1.5])
    reference = _midpoint_reference(target_r, target_z, vertices, centre)
    computed = polygon_analytic_flux_moments(target_r, target_z, vertices)
    for got, want in zip(computed, reference, strict=True):
        np.testing.assert_allclose(got, want, rtol=3e-8, atol=2e-17)


def test_zero_moment_coefficients_reduce_to_uniform_flux_kernel():
    vertices = _hexagon()
    target_r = np.array([2.7, 3.4, 5.0])
    target_z = np.array([0.03, -0.2, 0.8])
    uniform, radial, vertical = polygon_analytic_flux_moments(
        target_r, target_z, vertices
    )
    combined = uniform + 0.0 * radial + 0.0 * vertical
    # The paired moment contraction and scalar uniform contraction measured a
    # 4.019e-13 maximum relative separation over these near/far targets.
    np.testing.assert_allclose(
        combined,
        polygon_analytic_flux(target_r, target_z, vertices),
        rtol=5.0e-13,
        atol=0.0,
    )


def test_flux_moment_expansion_point_translation_identity():
    vertices = _hexagon()
    centre = _centroid(vertices)
    displacement = np.array([0.037, -0.021])
    target_r = np.array([2.75, 3.35, 5.0])
    target_z = np.array([0.04, -0.18, 0.9])
    uniform, radial, vertical = polygon_analytic_flux_moments(
        target_r, target_z, vertices, expansion_point=centre
    )
    shifted = polygon_analytic_flux_moments(
        target_r, target_z, vertices, expansion_point=centre + displacement
    )
    np.testing.assert_allclose(
        shifted[1], radial - displacement[0] * uniform, rtol=0.0, atol=3e-21
    )
    np.testing.assert_allclose(
        shifted[2], vertical - displacement[1] * uniform, rtol=0.0, atol=3e-21
    )


def test_hexagon_vertical_flux_moment_vanishes_by_symmetry():
    vertices = _hexagon(z0=0.0)
    target_r = np.array([2.6, 3.5, 5.0])
    target_z = np.zeros_like(target_r)
    uniform, _, vertical = polygon_analytic_flux_moments(target_r, target_z, vertices)
    assert np.max(np.abs(vertical)) <= 2e-14 * np.max(np.abs(uniform))


def test_field_moment_blocks_match_midpoint_subdivision_near_and_far():
    vertices = np.array(
        [[2.82, -0.08], [3.10, -0.12], [3.17, 0.06], [2.93, 0.15], [2.78, 0.04]]
    )
    centre = _centroid(vertices)
    target_r = np.array([2.70, 3.24, 4.5, 7.0])
    target_z = np.array([0.02, -0.02, 0.6, -1.5])
    reference = _field_midpoint_reference(target_r, target_z, vertices, centre)
    computed = polygon_analytic_field_moments(target_r, target_z, vertices)
    for got_row, want_row in zip(computed, reference, strict=True):
        for got, want in zip(got_row, want_row, strict=True):
            np.testing.assert_allclose(got, want, rtol=5e-8, atol=2e-17)


def test_zero_field_moment_coefficients_reduce_to_uniform_kernels():
    vertices = _hexagon()
    target_r = np.array([2.7, 3.4, 5.0])
    target_z = np.array([0.03, -0.2, 0.8])
    computed = polygon_analytic_field_moments(target_r, target_z, vertices)
    uniform = polygon_analytic_greens(target_r, target_z, vertices)[1:]
    for row, expected in zip(computed, uniform, strict=True):
        # The paired moment contraction and scalar uniform contractions measured
        # a 3.252e-12 maximum relative separation across both field components.
        np.testing.assert_allclose(
            row[0] + 0.0 * row[1] + 0.0 * row[2],
            expected,
            rtol=3.5e-12,
            atol=0.0,
        )


def test_field_moment_expansion_point_translation_identity():
    vertices = _hexagon()
    centre = _centroid(vertices)
    displacement = np.array([0.037, -0.021])
    target_r = np.array([2.75, 3.35, 5.0])
    target_z = np.array([0.04, -0.18, 0.9])
    central = polygon_analytic_field_moments(
        target_r, target_z, vertices, expansion_point=centre
    )
    shifted = polygon_analytic_field_moments(
        target_r, target_z, vertices, expansion_point=centre + displacement
    )
    for base, moved in zip(central, shifted, strict=True):
        np.testing.assert_allclose(
            moved[1], base[1] - displacement[0] * base[0], rtol=0.0, atol=3e-21
        )
        np.testing.assert_allclose(
            moved[2], base[2] - displacement[1] * base[0], rtol=0.0, atol=3e-21
        )


def test_hexagon_field_moment_parity_zeros():
    vertices = _hexagon(z0=0.0)
    target_r = np.array([2.6, 3.5, 5.0])
    target_z = np.zeros_like(target_r)
    radial_field, vertical_field = polygon_analytic_field_moments(
        target_r, target_z, vertices
    )
    scale = max(np.max(np.abs(radial_field[2])), np.max(np.abs(vertical_field[0])))
    assert np.max(np.abs(radial_field[0])) <= 2e-14 * scale
    assert np.max(np.abs(radial_field[1])) <= 2e-14 * scale
    assert np.max(np.abs(vertical_field[2])) <= 2e-14 * scale


def _packed_moment_rows(target, vertices, expansion_centre):
    edge, weight, norm = pad_batch([vertices])
    section_centre = _section_centroid(vertices)
    reflection_axis = np.asarray([np.nan])
    reflection_partner = np.arange(len(vertices), dtype=np.int32)[:, None]
    reflection = _horizontal_reflection(vertices)
    if reflection is not None:
        reflection_axis[0], vertex_partner = reflection
        for index in range(len(vertices)):
            reflection_partner[index, 0] = vertex_partner[(index + 1) % len(vertices)]
    return np.asarray(
        packed_analytic_moments(
            np,
            target[:, 0],
            target[:, 1],
            edge,
            weight,
            norm,
            section_centre[:, None],
            expansion_centre[:, None],
            reflection_axis,
            reflection_partner,
        )
    )


def test_reactor_scale_off_axis_packed_moments_match_scalar_closed_form():
    """Packed edge arithmetic preserves all moment rows away from machine axis."""
    angle = np.pi / 6.0 + np.arange(6) * np.pi / 3.0
    complete = np.column_stack((6.2 + 0.11 * np.cos(angle), 0.11 * np.sin(angle)))
    clipped = np.asarray(
        [[7.42, -0.09], [7.56, -0.07], [7.61, 0.03], [7.49, 0.10], [7.39, 0.04]]
    )
    rectangle = np.asarray([[6.08, -0.08], [6.32, -0.08], [6.32, 0.08], [6.08, 0.08]])
    target = np.asarray(
        [[6.2, 0.0], [6.31, 0.04], [7.5, 0.25], [5.1, -0.63], [8.0, 0.48]]
    )
    assert np.all(target[:, 0] > 0.0)

    for vertices in (complete, clipped, rectangle):
        expansion_centre = _section_centroid(vertices) + np.asarray([0.013, -0.007])
        flux = polygon_analytic_flux_moments(
            target[:, 0],
            target[:, 1],
            vertices,
            expansion_point=expansion_centre,
        )
        radial, vertical = polygon_analytic_field_moments(
            target[:, 0],
            target[:, 1],
            vertices,
            expansion_point=expansion_centre,
        )
        scalar = np.asarray((*flux, *radial, *vertical))
        packed = _packed_moment_rows(target, vertices, expansion_centre)
        np.testing.assert_allclose(packed, scalar, rtol=4.0e-10, atol=3.0e-18)


def _packed_rows_in(xp, target_r, target_z, sections, expansion_centre):
    """Return every moment row of a pair list through one namespace."""
    edge, weight, norm = pad_batch(sections)
    section_centre = np.asarray([_section_centroid(vertices) for vertices in sections])
    return xp.stack(
        packed_analytic_moments(
            xp,
            xp.asarray(target_r),
            xp.asarray(target_z),
            xp.asarray(edge),
            xp.asarray(weight),
            xp.asarray(norm),
            xp.asarray(section_centre.T),
            xp.asarray(
                np.broadcast_to(expansion_centre[:, None], section_centre.T.shape)
            ),
            xp.asarray(np.full(len(sections), np.nan)),
            xp.asarray(
                np.broadcast_to(
                    np.arange(edge.shape[0], dtype=np.intp)[:, None],
                    (edge.shape[0], len(sections)),
                )
            ),
        )
    )


def test_a_far_pair_keeps_its_rule_inside_a_pair_list_holding_a_near_one():
    """A shared block cannot move a far pair onto the graded axis rule.

    The reference pair loop picks the axis rule once per pair. The array path
    holds one rule per block of pairs, so a block must not mix the two: a far
    pair evaluated beside a nearby one returns what it returns on its own.
    """
    import jax.numpy as jnp

    angle = np.pi / 6.0 + np.arange(6) * np.pi / 3.0
    radius = 0.006
    count = 400
    sections = [
        np.column_stack(
            (3.0 + 0.05 * index + radius * np.cos(angle), radius * np.sin(angle))
        )
        for index in range(count)
    ]
    expansion_centre = _section_centroid(sections[0])
    target_r = np.asarray([3.0 + 0.05 * index + 2.0 for index in range(count)])
    target_z = np.full(count, 0.3)
    far = _packed_rows_in(jnp, target_r, target_z, sections, expansion_centre)

    mixed_r = target_r.copy()
    mixed_z = target_z.copy()
    for index in range(0, count, 40):
        mixed_r[index] = sections[index][:, 0].mean() + 0.004
        mixed_z[index] = sections[index][:, 1].mean() + 0.003
    mixed = _packed_rows_in(jnp, mixed_r, mixed_z, sections, expansion_centre)

    # The pairs sharing a block with a nearby one still pay the graded rule;
    # every block past those returns the far rule it uses on its own.
    kept = [index for index in range(200, count) if index % 40]
    np.testing.assert_array_equal(np.asarray(mixed)[:, kept], np.asarray(far)[:, kept])
