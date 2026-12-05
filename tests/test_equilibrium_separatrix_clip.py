"""Conservative cell supports cut by a traced separatrix."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from scipy import integrate
import jax.numpy as jnp

import nova.equilibrium.separatrix_clip as separatrix_clip
from nova.equilibrium.clip_quadrature import _straight_edge_monomial_moments
from nova.equilibrium.separatrix_clip import (
    AtomicCellMesh,
    _traced_level_arc,
    complete_polynomial_powers,
    padded_linear_current_moments,
    padded_polynomial_current_moments,
    TracedCapacityRefusalError,
    traced_polygon_vertex_capacity,
)
from nova.equilibrium.observation import clipped_support_quadrature
from nova.jax.config import configure_dtypes


def test_polynomial_current_moments_match_adaptive_triangle_quadrature():
    """Degree-nine density and degree-ten moments are exact on a clipped polygon."""
    centre = np.asarray([1.7, -0.25])
    scale = np.asarray([0.31, 0.23])
    polygon = centre + scale * np.asarray(
        [[-0.8, -0.7], [0.9, -0.55], [0.65, 0.8], [-0.35, 0.95], [-0.9, 0.1]]
    )
    powers = complete_polynomial_powers(9)
    coefficients = np.asarray(
        [(-1.0) ** column / (column + 1.0) for column in range(len(powers))]
    )
    vertices = np.zeros((1, 8, 2))
    vertices[0, : len(polygon)] = polygon
    actual = padded_polynomial_current_moments(
        vertices,
        np.asarray([len(polygon)]),
        centre[None, :],
        scale[None, :],
        coefficients[None, :],
    )

    def density(radius, height):
        u = (radius - centre[0]) / scale[0]
        v = (height - centre[1]) / scale[1]
        return sum(
            coefficient * u**radial * v**vertical
            for coefficient, (radial, vertical) in zip(
                coefficients, powers, strict=True
            )
        )

    expected = np.zeros(3)
    anchor = polygon[0]
    for first, second in zip(polygon[1:-1], polygon[2:], strict=True):
        edge = np.column_stack((first - anchor, second - anchor))
        determinant = abs(float(np.linalg.det(edge)))
        for component, weight in enumerate(
            (
                lambda radius, height: 1.0,
                lambda radius, height: radius - centre[0],
                lambda radius, height: height - centre[1],
            )
        ):
            value, _error = integrate.dblquad(
                lambda vertical_coordinate, radial_coordinate: (
                    density(
                        anchor[0]
                        + radial_coordinate * edge[0, 0]
                        + vertical_coordinate * edge[0, 1],
                        anchor[1]
                        + radial_coordinate * edge[1, 0]
                        + vertical_coordinate * edge[1, 1],
                    )
                    * weight(
                        anchor[0]
                        + radial_coordinate * edge[0, 0]
                        + vertical_coordinate * edge[0, 1],
                        anchor[1]
                        + radial_coordinate * edge[1, 0]
                        + vertical_coordinate * edge[1, 1],
                    )
                    * determinant
                ),
                0.0,
                1.0,
                0.0,
                lambda radial_coordinate: 1.0 - radial_coordinate,
                epsabs=2.0e-13,
                epsrel=2.0e-13,
            )
            expected[component] += value

    np.testing.assert_allclose(
        np.r_[np.asarray(actual[0]), np.asarray(actual[1]).ravel()],
        expected,
        rtol=2.0e-13,
        atol=2.0e-13,
    )


def _staggered_rectangles(
    radial_count: int,
    vertical_count: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return the unsplit cells of a half-offset rectangular tiling."""
    vertical_span = 2.6
    height = vertical_span / (vertical_count - 1)
    width = height / (np.sqrt(3.0) / 2.0)
    radial_index, vertical_index = np.indices((radial_count, vertical_count))
    radius = 3.0 + width * (
        radial_index
        - 0.5 * (radial_count - 1)
        + 0.5 * (vertical_index - 0.5 * (vertical_count - 1))
    )
    vertical = height * (vertical_index - 0.5 * (vertical_count - 1))
    centre = np.column_stack((radius.ravel(), vertical.ravel()))
    half = np.asarray([0.5 * width, 0.5 * height])
    corner = np.asarray([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    cells = [point + corner * half for point in centre]
    return cells, centre


def _ellipse_level(points: np.ndarray) -> np.ndarray:
    radial = (points[:, 0] - 3.0) / 0.78
    vertical = points[:, 1] / 0.57
    return 1.0 - radial**2 - vertical**2


@pytest.mark.parametrize(
    ("radial_count", "vertical_count"),
    [(15, 17), (17, 27), (23, 35), (29, 45)],
)
def test_patch_area_matches_same_crossing_lcfs_on_every_grid(
    radial_count: int,
    vertical_count: int,
):
    cells, centre = _staggered_rectangles(radial_count, vertical_count)
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)

    clipped = mesh.clip(_ellipse_level(mesh.node_coordinates))

    assert clipped.contour_closed
    assert clipped.boundary.sum() > 0
    assert np.any(clipped.included & (_ellipse_level(centre) < 0.0))
    assert clipped.patch_area_sum == pytest.approx(
        clipped.contour_area, rel=0.0, abs=1.0e-12
    )


def test_t_junctions_share_one_atomic_edge_crossing():
    cells, centre = _staggered_rectangles(17, 27)
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)

    clipped = mesh.clip(_ellipse_level(mesh.node_coordinates))

    assert np.max(mesh.cell_vertex_count) == 6
    for crossing in clipped.contour_vertices[: clipped.contour_vertex_count]:
        occurrences = 0
        for vertices, count in zip(
            clipped.support_vertices, clipped.vertex_count, strict=True
        ):
            occurrences += np.count_nonzero(
                np.all(
                    vertices[:count].view(np.uint64) == crossing.view(np.uint64), axis=1
                )
            )
        assert occurrences == 2
    relative_residual = (
        abs(clipped.patch_area_sum - clipped.contour_area) / clipped.contour_area
    )
    assert relative_residual < 1.0e-12


def test_any_intersection_includes_a_centroid_outside_cell():
    cells, centre = _staggered_rectangles(17, 27)
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)

    clipped = mesh.clip(_ellipse_level(mesh.node_coordinates))
    counterexample = np.flatnonzero(clipped.included & (_ellipse_level(centre) < 0.0))

    assert len(counterexample) > 0
    assert np.all(clipped.area[counterexample] > 0.0)
    assert np.all(clipped.boundary[counterexample])


def test_exact_zero_shared_corner_has_one_contour_vertex():
    cells = []
    centroids = []
    for lower_radial in range(-2, 2):
        for lower_vertical in range(-2, 2):
            cells.append(
                np.asarray(
                    [
                        [lower_radial, lower_vertical],
                        [lower_radial + 1, lower_vertical],
                        [lower_radial + 1, lower_vertical + 1],
                        [lower_radial, lower_vertical + 1],
                    ],
                    dtype=float,
                )
            )
            centroids.append([lower_radial + 0.5, lower_vertical + 0.5])
    mesh = AtomicCellMesh.from_cells(cells, centroids=np.asarray(centroids))
    level = (
        1.0 - np.abs(mesh.node_coordinates[:, 0]) - np.abs(mesh.node_coordinates[:, 1])
    )

    clipped = mesh.clip(level)
    contour = clipped.contour_vertices[: clipped.contour_vertex_count]

    assert clipped.contour_closed
    assert clipped.contour_vertex_count == 4
    assert len(np.unique(contour, axis=0)) == 4
    assert clipped.patch_area_sum == pytest.approx(2.0, rel=0.0, abs=1.0e-12)
    assert clipped.contour_area == pytest.approx(2.0, rel=0.0, abs=1.0e-12)


def test_degenerate_excluded_cell_has_zero_area_moments(monkeypatch):
    """A three-vertex line has no measure even when reduction leaves roundoff."""
    cell = np.asarray(
        [
            [0.0, 0.0],
            [0.10329404911394112, 0.0],
            [0.6447779661688666, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]
    )
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[0.41, 0.39]]))
    flux = np.full(len(mesh.node_coordinates), -1.0)
    for point, value in zip(cell[:3], (0.0, 1.0, 0.0), strict=True):
        node = np.flatnonzero(np.all(mesh.node_coordinates == point, axis=1))
        assert len(node) == 1
        flux[node[0]] = value

    original = separatrix_clip._centred_degree_two_moments
    captured = {}

    def record_polygon(vertices, count, centroids):
        captured["count"] = np.asarray(count)
        captured["raw"] = np.asarray(
            _straight_edge_monomial_moments(
                vertices - centroids[:, None, :], count, max_degree=2
            )
        )
        return original(vertices, count, centroids)

    monkeypatch.setattr(separatrix_clip, "_centred_degree_two_moments", record_polygon)
    clipped = mesh.clip(flux)

    assert captured["count"][0] == 3
    assert captured["raw"][0, 0] == 0.0
    assert np.any(captured["raw"][0, 1:] != 0.0)
    assert not clipped.included[0]
    assert clipped.vertex_count[0] == 0
    np.testing.assert_array_equal(clipped.area, [0.0])
    np.testing.assert_array_equal(clipped.first_area_moment, [[0.0, 0.0]])
    np.testing.assert_array_equal(clipped.second_area_moment, np.zeros((1, 2, 2)))


def test_linear_current_moments_use_the_clipped_support_about_fixed_centroid():
    cell = np.asarray([[1.5, -0.5], [2.5, -0.5], [2.5, 0.5], [1.5, 0.5]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[2.0, 0.0]]))
    clipped = mesh.clip(mesh.node_coordinates[:, 0] - 2.0)

    moments = clipped.linear_current_moments(
        density=np.asarray([3.0]),
        gradient=np.asarray([[5.0, 7.0]]),
    )

    assert clipped.area[0] == pytest.approx(0.5)
    assert clipped.first_area_moment[0] == pytest.approx([0.125, 0.0])
    np.testing.assert_allclose(
        clipped.second_area_moment[0],
        [[1.0 / 24.0, 0.0], [0.0, 1.0 / 24.0]],
        rtol=0.0,
        atol=1.0e-15,
    )
    assert moments.current[0] == pytest.approx(3.0 * 0.5 + 5.0 * 0.125)
    assert moments.first[0] == pytest.approx([3.0 * 0.125 + 5.0 / 24.0, 7.0 / 24.0])


def _padded_moments(mesh: AtomicCellMesh, flux: np.ndarray):
    clipped = mesh.clip(flux)
    density = 2.0 + 0.2 * (mesh.centroids[:, 0] - 3.0) - 0.1 * mesh.centroids[:, 1]
    gradient = np.broadcast_to(np.asarray([0.2, -0.1]), mesh.centroids.shape)
    current, first = padded_linear_current_moments(
        clipped.support_vertices,
        clipped.vertex_count,
        mesh.centroids,
        density,
        gradient,
    )
    return clipped, np.asarray(current), np.asarray(first)


def test_perturbed_flux_moves_every_boundary_current_moment_continuously():
    cells, centre = _staggered_rectangles(17, 27)
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)
    flux = _ellipse_level(mesh.node_coordinates)
    epsilon = 1.0e-5

    base, base_current, base_first = _padded_moments(mesh, flux)
    fine, fine_current, fine_first = _padded_moments(mesh, flux + epsilon)
    coarse, coarse_current, coarse_first = _padded_moments(mesh, flux + 2.0 * epsilon)

    np.testing.assert_array_equal(fine.boundary, base.boundary)
    np.testing.assert_array_equal(coarse.boundary, base.boundary)
    active = base.boundary
    fine_current_delta = np.abs(fine_current - base_current)[active]
    coarse_current_delta = np.abs(coarse_current - base_current)[active]
    fine_first_delta = np.linalg.norm(fine_first - base_first, axis=1)[active]
    coarse_first_delta = np.linalg.norm(coarse_first - base_first, axis=1)[active]
    assert np.all(fine_current_delta > 0.0)
    assert np.all(fine_first_delta > 0.0)
    assert np.linalg.norm(coarse_current_delta) / np.linalg.norm(
        fine_current_delta
    ) == pytest.approx(2.0, rel=2.0e-3)
    assert np.linalg.norm(coarse_first_delta) / np.linalg.norm(
        fine_first_delta
    ) == pytest.approx(2.0, rel=2.0e-3)


def test_centroid_selection_jumps_while_intersection_moments_are_continuous():
    cell = np.asarray([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[0.0, 0.0]]))
    epsilon = 1.0e-6
    density = np.asarray([2.0])
    gradient = np.zeros((1, 2))

    clipped_current = []
    centroid_current = []
    for displacement in (-epsilon, epsilon):
        flux = mesh.node_coordinates[:, 0] - displacement
        clipped = mesh.clip(flux)
        current, _first = padded_linear_current_moments(
            clipped.support_vertices,
            clipped.vertex_count,
            mesh.centroids,
            density,
            gradient,
        )
        clipped_current.append(float(current[0]))
        centroid_inside = -displacement > 0.0
        centroid_current.append(float(centroid_inside * density[0] * 4.0))

    clipped_change = abs(clipped_current[1] - clipped_current[0])
    centroid_jump = abs(centroid_current[1] - centroid_current[0])
    assert clipped_change == pytest.approx(8.0 * epsilon, rel=1.0e-9)
    assert centroid_jump == pytest.approx(8.0)
    assert centroid_jump / clipped_change == pytest.approx(1.0 / epsilon)


def test_moving_separatrix_padded_contraction_traces_once():
    import jax
    import jax.numpy as jnp

    from nova.jax.config import configure_dtypes

    configure_dtypes()
    cells, centre = _staggered_rectangles(17, 27)
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)
    density = jnp.asarray(
        2.0 + 0.2 * (mesh.centroids[:, 0] - 3.0) - 0.1 * mesh.centroids[:, 1]
    )
    gradient = jnp.broadcast_to(jnp.asarray([0.2, -0.1]), mesh.centroids.shape)
    trace_count = 0

    def traced(vertices, count, centroids):
        nonlocal trace_count
        trace_count += 1
        return padded_linear_current_moments(
            vertices, count, centroids, density, gradient
        )

    compiled = jax.jit(traced)
    shapes = set()
    for displacement in np.linspace(-0.025, 0.025, 12):
        points = mesh.node_coordinates.copy()
        points[:, 0] -= displacement
        clipped = mesh.clip(_ellipse_level(points))
        shapes.add((clipped.support_vertices.shape, clipped.vertex_count.shape))
        current, first = compiled(
            jnp.asarray(clipped.support_vertices),
            jnp.asarray(clipped.vertex_count),
            jnp.asarray(mesh.centroids),
        )
        jax.block_until_ready((current, first))
        expected = clipped.linear_current_moments(
            np.asarray(density), np.asarray(gradient)
        )
        np.testing.assert_allclose(
            current, expected.current, rtol=2.0e-13, atol=1.0e-14
        )
        np.testing.assert_allclose(first, expected.first, rtol=2.0e-13, atol=1.0e-14)

    assert shapes == {((459, 12, 2), (459,))}
    assert trace_count == 1


@pytest.mark.parametrize(
    ("radial_count", "vertical_count"),
    [(15, 17), (17, 27), (23, 35)],
)
def test_traced_clip_matches_host_supports_and_linear_moments(
    radial_count: int, vertical_count: int
):
    cells, centre = _staggered_rectangles(radial_count, vertical_count)
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)
    flux = _ellipse_level(mesh.node_coordinates)
    density = 2.0 + 0.2 * (centre[:, 0] - 3.0) - 0.1 * centre[:, 1]
    gradient = np.broadcast_to(np.asarray([0.2, -0.1]), centre.shape)

    host = mesh.clip(flux)
    traced = mesh.traced_clip(flux)
    host_moments = host.linear_current_moments(density, gradient)
    traced_current, traced_first = traced.linear_current_moments(density, gradient)

    np.testing.assert_array_equal(traced.vertex_count, host.vertex_count)
    np.testing.assert_allclose(
        traced.support_vertices, host.support_vertices, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(traced.area, host.area, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(
        traced_current, host_moments.current, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        traced_first, host_moments.first, rtol=1.0e-14, atol=1.0e-14
    )
    assert abs(float(traced.patch_area_sum - traced.contour_area)) < 1.0e-12


def test_curved_clip_follows_the_quadratic_level_set_in_a_rectangular_cell():
    """A curved boundary contributes its arc rather than its crossing chord."""
    configure_dtypes()
    cell = np.asarray([[-0.5, -0.5], [1.2, -0.5], [1.2, 0.5], [-0.5, 0.5]])
    centre = np.asarray([[0.35, 0.0]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=centre)
    coefficient = jnp.asarray([[1.0, 0.0, 0.0, -1.0, 0.0, -1.0]])
    signed = 1.0 - jnp.sum(jnp.asarray(mesh.node_coordinates) ** 2, axis=1)

    support = mesh.traced_clip(
        signed,
        curve_coefficient=coefficient,
        curve_centre=jnp.zeros((1, 2)),
        curve_scale=jnp.ones((1, 2)),
    )

    angle = np.pi / 3.0
    chord_x = np.sqrt(3.0) / 2.0
    segment_area = 0.5 * (angle - np.sin(angle))
    expected_area = chord_x + 0.5 + segment_area
    assert bool(support.boundary[0])
    assert int(support.vertex_count[0]) == 515
    np.testing.assert_allclose(
        support.area[0], expected_area, rtol=5.0e-7, atol=1.0e-12
    )


def test_convex_quadratic_clip_stays_continuous_across_four_crossings():
    """A captured boundary vertex crossing cannot invent a saddle or lose area."""
    from nova.equilibrium.clip_quadrature import _quadratic_support

    configure_dtypes()
    assert jax.config.jax_enable_x64
    data = json.loads(
        (Path(__file__).parent / "data/quadratic_clip_transition.json").read_text()
    )
    operands = {
        key: jnp.asarray(value["values"], dtype=value["dtype"])
        for key, value in data.items()
    }
    polygon = np.asarray(operands["vertices"])[0, : int(operands["count"][0])]
    origin, scale = operands["origin"], operands["scale"]
    coefficient = operands["coefficient"]
    # This vertex lies between two outward-going runs of the curved polygon.
    vertex = operands["vertices"][:, 62:63]
    contact = -separatrix_clip._traced_quadratic_value(
        vertex, coefficient.at[:, 0].set(0.0), origin, scale
    )[0, 0]

    def measure(constant):
        values = coefficient.at[:, 0].set(constant)
        support = _quadratic_support(**(operands | {"coefficient": values}))
        signed = separatrix_clip._traced_quadratic_value(
            operands["vertices"], values, origin, scale
        )[0]
        slot = jnp.arange(signed.size)
        following = jnp.where(slot + 1 < operands["count"][0], slot + 1, 0)
        crossing_count = jnp.sum(
            (slot < operands["count"][0]) & ((signed > 0) != (signed[following] > 0))
        )
        moments = jnp.concatenate(
            (
                support.area,
                support.first_area_moment.ravel(),
                support.second_area_moment.ravel(),
            )
        )
        return moments, crossing_count, support.saddle[0]

    measure_many = jax.jit(jax.vmap(measure))
    delta = 128 * np.spacing(float(contact))
    close, crossings, saddle = jax.block_until_ready(
        measure_many(contact + jnp.asarray([-delta, delta]))
    )
    np.testing.assert_array_equal(crossings, [2, 4])
    # Moment scales bound the roundoff of the centred polygon reduction.
    radius = np.max(np.abs(polygon - np.asarray(operands["centres"])[0]), axis=0)
    local_polygon = polygon - polygon[0]
    following = np.roll(local_polygon, -1, axis=0)
    full_area = (
        abs(
            np.sum(
                local_polygon[:, 0] * following[:, 1]
                - local_polygon[:, 1] * following[:, 0]
            )
        )
        / 2
    )
    scales = full_area * np.r_[1.0, radius, np.outer(radius, radius).ravel()]
    roundoff = 1024 * np.finfo(np.float64).eps * scales
    assert np.all(np.abs(np.asarray(close[1] - close[0])) <= roundoff), (
        np.asarray(close),
        roundoff,
        np.asarray(saddle),
    )
    np.testing.assert_array_equal(saddle, False)

    constants = contact + jnp.linspace(-2e-10, 2e-10, 17)
    walk, _, _ = jax.block_until_ready(measure_many(constants))
    local = (polygon - np.asarray(origin)[0]) / np.asarray(scale)[0]
    c = np.asarray(coefficient)[0]
    radial_gradient = (c[1] + 2 * c[3] * local[:, 0] + c[4] * local[:, 1]) / float(
        scale[0, 0]
    )
    assert np.all(radial_gradient < 0)
    perimeter = np.sum(np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1))
    area_bound = perimeter / np.min(np.abs(radial_gradient)) * np.diff(constants)
    moment_bound = np.asarray(area_bound)[:, None] * (scales / full_area) + roundoff
    assert np.all(np.abs(np.diff(np.asarray(walk), axis=0)) <= moment_bound)


def test_spline_clip_brackets_both_edges_adjacent_to_an_outside_corner():
    """A participating corner sliver contributes two vertex-bracketed roots."""
    configure_dtypes()
    cell = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[0.5, 0.5]]))

    def level(points):
        return 1.5 - points[..., 0] ** 2 - points[..., 1] ** 2

    support = mesh.traced_clip(
        level(jnp.asarray(mesh.node_coordinates)),
        curve_evaluator=level,
        participating_cell=jnp.asarray([True]),
    )

    root = np.sqrt(0.5)
    sliver, _error = integrate.quad(
        lambda radial: 1.0 - np.sqrt(1.5 - radial**2), root, 1.0
    )
    assert bool(support.boundary[0])
    assert int(support.vertex_count[0]) > len(cell)
    np.testing.assert_allclose(support.area[0], 1.0 - sliver, rtol=5.0e-7, atol=1.0e-12)


def test_spline_arc_samples_remain_inside_the_atomic_cell():
    """A traced boundary chain cannot add area outside its owning cell."""
    configure_dtypes()
    cell = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[0.5, 0.5]]))

    def level(points):
        radial, vertical = points[..., 0], points[..., 1]
        return 1.2 - 1.6 * (vertical - 0.5) ** 2 - radial

    support = mesh.traced_clip(
        level(jnp.asarray(mesh.node_coordinates)),
        curve_evaluator=level,
        participating_cell=jnp.asarray([True]),
    )

    polygon = np.asarray(support.support_vertices[0, : support.vertex_count[0]])
    assert bool(support.boundary[0])
    assert int(support.vertex_count[0]) > len(cell)
    assert np.all(polygon >= -1.0e-14)
    assert np.all(polygon <= 1.0 + 1.0e-14)
    assert float(support.area[0]) <= 1.0 + 1.0e-14


def test_traced_clip_takes_the_level_root_tracer_as_an_explicit_argument():
    """The gap tracer is supplied by the caller, not read from a module global."""
    configure_dtypes()
    cell = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[0.5, 0.5]]))

    def level(points):
        return 1.5 - points[..., 0] ** 2 - points[..., 1] ** 2

    signed = level(jnp.asarray(mesh.node_coordinates))
    participation = jnp.asarray([True])
    default = mesh.traced_clip(
        signed, curve_evaluator=level, participating_cell=participation
    )
    assert int(default.vertex_count[0]) > len(cell)

    explicit_default = mesh.traced_clip(
        signed,
        curve_evaluator=level,
        participating_cell=participation,
        arc_tracer=_traced_level_arc,
    )
    np.testing.assert_array_equal(
        explicit_default.support_vertices, default.support_vertices
    )
    np.testing.assert_array_equal(explicit_default.vertex_count, default.vertex_count)

    calls = 0

    def counting_tracer(start, end, evaluator, inside_vertex):
        nonlocal calls
        calls += 1
        return _traced_level_arc(start, end, evaluator, inside_vertex)

    counted = mesh.traced_clip(
        signed,
        curve_evaluator=level,
        participating_cell=participation,
        arc_tracer=counting_tracer,
    )
    assert calls > 0
    np.testing.assert_array_equal(counted.support_vertices, default.support_vertices)

    def shallow_arc(start, end, evaluator, inside_vertex):
        traced = _traced_level_arc(start, end, evaluator, inside_vertex)
        parameter = jnp.linspace(0.0, 1.0, traced.shape[1], dtype=start.dtype)
        chord_line = (
            start[:, None, :] + parameter[None, :, None] * (end - start)[:, None, :]
        )
        return 0.5 * (traced + chord_line)

    substituted = mesh.traced_clip(
        signed,
        curve_evaluator=level,
        participating_cell=participation,
        arc_tracer=shallow_arc,
    )
    assert not np.allclose(
        np.asarray(substituted.area), np.asarray(default.area), rtol=1.0e-12
    )


def test_traced_clip_matches_exact_zero_corner_and_tangential_cells():
    cells = [
        np.asarray([[r, z], [r + 1, z], [r + 1, z + 1], [r, z + 1]], dtype=float)
        for r in range(-2, 2)
        for z in range(-2, 2)
    ]
    centre = np.asarray(
        [[r + 0.5, z + 0.5] for r in range(-2, 2) for z in range(-2, 2)]
    )
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)
    flux = (
        1.0 - np.abs(mesh.node_coordinates[:, 0]) - np.abs(mesh.node_coordinates[:, 1])
    )

    host = mesh.clip(flux)
    traced = mesh.traced_clip(flux)
    density = 1.5 + 0.1 * centre[:, 0] - 0.2 * centre[:, 1]
    gradient = np.broadcast_to(np.asarray([0.1, -0.2]), centre.shape)
    host_moments = host.linear_current_moments(density, gradient)
    traced_current, traced_first = traced.linear_current_moments(density, gradient)

    np.testing.assert_array_equal(traced.vertex_count, host.vertex_count)
    np.testing.assert_array_equal(traced.boundary, host.boundary)
    np.testing.assert_allclose(
        traced.support_vertices, host.support_vertices, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(traced.area, host.area, rtol=1.0e-14, atol=1.0e-14)
    np.testing.assert_allclose(
        traced_current, host_moments.current, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        traced_first, host_moments.first, rtol=1.0e-14, atol=1.0e-14
    )
    assert float(traced.patch_area_sum) == pytest.approx(2.0, abs=1.0e-14)
    assert float(traced.contour_area) == pytest.approx(2.0, abs=1.0e-14)


def test_clipped_observation_quadrature_carries_exact_area_and_linear_current():
    """A crossing support contributes its clipped measure; an excluded one is zero."""
    cells = [np.asarray([[1.0, -1.0], [2.0, -1.0], [2.0, 1.0], [1.0, 1.0]])]
    centre = np.asarray([[1.5, 0.0]])
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)
    support = mesh.traced_clip(1.7 - mesh.node_coordinates[:, 0])
    points, weights = clipped_support_quadrature(support, np.asarray([True]))
    density = 3.0 + 0.4 * (points[..., 0] - centre[0, 0]) - 0.2 * points[..., 1]
    observed_current = np.sum(np.asarray(weights * density), axis=1)
    exact_current, _first = support.linear_current_moments(
        np.asarray([3.0]), np.asarray([[0.4, -0.2]])
    )
    np.testing.assert_allclose(np.sum(weights, axis=1), support.area, atol=2.0e-15)
    np.testing.assert_allclose(observed_current, exact_current, atol=2.0e-14)
    assert float(support.area[0]) == pytest.approx(1.4, abs=2.0e-15)

    _points, excluded_weight = clipped_support_quadrature(support, np.asarray([False]))
    np.testing.assert_array_equal(excluded_weight, np.zeros_like(excluded_weight))


def test_clipped_observation_quadrature_matches_adaptive_smooth_oracle():
    """The fixed high-order rule resolves a non-polynomial closure integrand."""
    cells = [np.asarray([[1.0, -0.8], [2.0, -0.8], [2.0, 0.9], [1.0, 0.9]])]
    centre = np.asarray([[1.5, 0.05]])
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)
    support = mesh.traced_clip(
        1.55 - mesh.node_coordinates[:, 0] - 0.15 * mesh.node_coordinates[:, 1]
    )
    points, weights = clipped_support_quadrature(support, np.asarray([True]))

    def integrand(point):
        radius, height = point
        return 2.0 * np.pi * radius * np.exp(0.2 * radius - 0.3 * height) / radius**2

    point_array = np.asarray(points)
    point_value = (
        2.0
        * np.pi
        * point_array[..., 0]
        * np.exp(0.2 * point_array[..., 0] - 0.3 * point_array[..., 1])
        / point_array[..., 0] ** 2
    )
    actual = float(np.sum(np.asarray(weights) * point_value))
    polygon = np.asarray(support.support_vertices[0, : support.vertex_count[0]])
    anchor = polygon[0]
    expected = 0.0
    for first, second in zip(polygon[1:-1], polygon[2:], strict=True):
        edge = np.column_stack((first - anchor, second - anchor))
        determinant = abs(float(np.linalg.det(edge)))
        value, _error = integrate.dblquad(
            lambda vertical, radial: (
                integrand(anchor + edge @ np.asarray([radial, vertical])) * determinant
            ),
            0.0,
            1.0,
            0.0,
            lambda radial: 1.0 - radial,
            epsabs=2.0e-13,
            epsrel=2.0e-13,
        )
        expected += value
    assert abs(actual - expected) <= 2.0e-12


def test_traced_clip_jits_once_and_vmaps_over_moving_separatrices():
    import jax
    import jax.numpy as jnp

    from nova.jax.config import configure_dtypes

    configure_dtypes()
    cells, centre = _staggered_rectangles(15, 17)
    mesh = AtomicCellMesh.from_cells(cells, centroids=centre)
    density = jnp.asarray(2.0 + 0.2 * (centre[:, 0] - 3.0) - 0.1 * centre[:, 1])
    gradient = jnp.broadcast_to(jnp.asarray([0.2, -0.1]), centre.shape)
    flux_bank = np.asarray(
        [
            _ellipse_level(mesh.node_coordinates - np.asarray([displacement, 0.0]))
            for displacement in np.linspace(-0.02, 0.02, 12)
        ]
    )
    trace_count = 0

    def clip_and_measure(flux):
        nonlocal trace_count
        trace_count += 1
        clipped = mesh.traced_clip(flux)
        points, weights = clipped_support_quadrature(
            clipped, jnp.ones(len(centre), dtype=bool)
        )
        current, first = clipped.linear_current_moments(density, gradient)
        return (
            clipped.area,
            clipped.patch_area_sum,
            clipped.contour_area,
            current,
            first,
            jnp.sum(points[..., 0] * weights),
        )

    compiled = jax.jit(clip_and_measure)
    for flux in flux_bank:
        area, patch_area, contour_area, current, first, radial_measure = compiled(
            jnp.asarray(flux)
        )
        jax.block_until_ready(
            (area, patch_area, contour_area, current, first, radial_measure)
        )
        assert abs(float(patch_area - contour_area)) < 1.0e-12
    assert trace_count == 1

    def clip_and_measure_without_count(flux):
        clipped = mesh.traced_clip(flux)
        return clipped, clipped.linear_current_moments(density, gradient)

    batched, batched_moments = jax.jit(jax.vmap(clip_and_measure_without_count))(
        jnp.asarray(flux_bank)
    )
    jax.block_until_ready((batched, batched_moments))
    np.testing.assert_allclose(
        batched.patch_area_sum, batched.contour_area, rtol=0.0, atol=1.0e-12
    )
    assert batched_moments[0].shape == (12, len(cells))
    assert batched_moments[1].shape == (12, len(cells), 2)


def test_traced_polygon_capacity_is_the_arc_plus_the_straight_chain():
    """The per-layout capacity is the arc per level run plus the straight chain."""
    capacity = traced_polygon_vertex_capacity(30)
    assert capacity == 128 + 30
    assert traced_polygon_vertex_capacity(34, 1) == 128 + 34
    assert traced_polygon_vertex_capacity(34, 2) == 2 * 128 + 34
    with pytest.raises(ValueError):
        traced_polygon_vertex_capacity(2)
    with pytest.raises(ValueError):
        traced_polygon_vertex_capacity(30, 0)


def test_spline_clip_admits_a_two_run_layout_at_the_two_run_bound():
    """Declaring the layout's two level runs admits both arcs, not one."""
    configure_dtypes()
    cell = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[0.5, 0.5]]))
    capacity = traced_polygon_vertex_capacity(int(mesh.support_capacity), 2)

    def saddle_level(points):
        radial, vertical = points[..., 0], points[..., 1]
        return (radial - 0.5) * (vertical - 0.5)

    signed = saddle_level(jnp.asarray(mesh.node_coordinates))
    support = mesh.traced_clip(signed, curve_evaluator=saddle_level, level_run_count=2)

    assert int(support.refused_cells()) == 0, "the two-run layout must be admitted"
    assert int(np.asarray(support.vertex_capacity)) == capacity
    assert int(support.vertex_count[0]) == 260, "both 128-sample arcs are realised"
    np.testing.assert_allclose(float(support.area[0]), 0.75, rtol=1.0e-12)
    support.assert_no_refusal()


def test_spline_clip_refuses_a_polygon_above_the_derived_capacity():
    """A two-run layout is refused under the one-arc bound, counted (not dropped).

    This is the declared negative control at its own default: the same layout
    ``level_run_count=2`` admits presents 260 live vertices against the
    one-arc bound derived for a single run, and the refusal is on the receipt.
    """
    configure_dtypes()
    cell = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([cell], centroids=np.asarray([[0.5, 0.5]]))
    capacity = traced_polygon_vertex_capacity(int(mesh.support_capacity))

    def saddle_level(points):
        radial, vertical = points[..., 0], points[..., 1]
        return (radial - 0.5) * (vertical - 0.5)

    signed = saddle_level(jnp.asarray(mesh.node_coordinates))
    support = mesh.traced_clip(signed, curve_evaluator=saddle_level)

    live = int(np.sum(np.asarray(signed) > 0.0))
    assert live >= 2, "the fixture must leave the level set on two runs"
    assert np.asarray(support.refused_cell_count).dtype == np.dtype("int32")
    assert int(support.refused_cells()) == 1, "the refusal must be counted"
    assert int(np.asarray(support.vertex_capacity)) == capacity
    with pytest.raises(TracedCapacityRefusalError):
        support.assert_no_refusal()
    assert int(np.asarray(support.included[0])) == 0
    assert int(support.vertex_count[0]) == 0
    assert float(support.area[0]) == 0.0
    assert capacity > 0


def test_clip_traces_one_polish_body_per_arc_kind():
    """Cell and branch counts must not replicate the root-polish program."""
    import jax

    configure_dtypes()
    square = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([square, square + [2.0, 0.0]])

    def level(points):
        return 0.75 - points[..., 1]

    calls = []

    def tracer(start, end, evaluator, inside):
        calls.append(start.shape)
        return _traced_level_arc(start, end, evaluator, inside)

    def clip(flux):
        return mesh.traced_clip(flux, curve_evaluator=level, arc_tracer=tracer)

    signed = level(jnp.asarray(mesh.node_coordinates))
    jax.make_jaxpr(clip)(signed)
    assert calls, "positive control: the supplied arc tracer must be reached"
    assert len(calls) == 2, f"unrolled arc polish bodies: {calls}"
    result = jax.jit(clip)(signed)
    np.testing.assert_allclose(result.area, [0.75, 0.75], rtol=1e-14)
    result.assert_no_refusal()


def test_saddle_wedges_share_one_half_arc_polish_body():
    """All four saddle regions return through the same fixed-budget tracer."""
    import jax

    configure_dtypes()
    square = np.asarray([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    mesh = AtomicCellMesh.from_cells([square])

    def level(points):
        return points[..., 0] * points[..., 1]

    calls = []

    def tracer(start, end, evaluator, inside):
        calls.append(start.shape)
        return _traced_level_arc(start, end, evaluator, inside)

    def wedges(flux):
        return mesh.traced_saddle_wedges(
            flux,
            saddle_vertex=jnp.asarray([0.0, 0.0]),
            core_reference=jnp.asarray([0.5, 0.5]),
            curve_evaluator=level,
            arc_tracer=tracer,
        )

    signed = level(jnp.asarray(mesh.node_coordinates))
    jax.make_jaxpr(wedges)(signed)
    assert calls, "positive control: saddle halves must be traced"
    assert len(calls) == 1, f"unrolled saddle half-arc bodies: {calls}"
    result = jax.jit(wedges)(signed)
    assert np.asarray(result.saddle).all()
    np.testing.assert_allclose(result.area, np.ones((1, 4)), rtol=1e-14)
