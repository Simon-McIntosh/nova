"""Material-law, geometry and analytic controls for production iron solves."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import PPoly
import shapely

from nova.biot import magnetisation as iron
from nova.biot.greens import greens_bz_br
from nova.biot.tiledassembly import cell_edges
from nova.jax.config import configure_dtypes
from tests.test_imas_iron_read import west as west

configure_dtypes()
assert jax.config.jax_enable_x64


@pytest.fixture(scope="module", autouse=True)
def reuse_identical_interactions():
    """Build each geometry/target operator once while varying the material law."""
    original = iron.cell_interaction
    cache = {}

    def response(polygons, radial, height, *, plan):
        key = (
            tuple(p.tobytes() for p in polygons),
            np.asarray(radial).tobytes(),
            np.asarray(height).tobytes(),
            plan,
        )
        if key not in cache:
            cache[key] = original(polygons, radial, height, plan=plan)
        return cache[key]

    original_average = iron.galerkin_cell_interaction
    averages = {}

    def averaged_response(polygons, *, plan):
        key = (tuple(p.tobytes() for p in polygons), plan)
        if key not in averages:
            averages[key] = original_average(polygons, plan=plan)
        return averages[key]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(iron, "galerkin_cell_interaction", averaged_response)
        patch.setattr(iron, "cell_interaction", response)
        yield


@lru_cache(maxsize=None)
def sphere():
    return (
        shapely.Point(0, 0)
        .buffer(0.5, 256)
        .intersection(shapely.box(0, -0.5, 0.5, 0.5))
    )


@lru_cache(maxsize=None)
def shell():
    return (
        shapely.Point(0, 0)
        .buffer(1, 512)
        .difference(shapely.Point(0, 0).buffer(0.9, 512))
        .intersection(shapely.box(0, -1, 1, 1))
    )


def two_radius_region():
    """Two concentric guards, so the interaction spans more than one radius."""
    outer = (
        shapely.Point(0, 0)
        .buffer(1.0, 128)
        .difference(shapely.Point(0, 0).buffer(0.9, 128))
    )
    inner = (
        shapely.Point(0, 0)
        .buffer(0.6, 128)
        .difference(shapely.Point(0, 0).buffer(0.55, 128))
    )
    return outer.union(inner).intersection(shapely.box(0, -1.2, 1.2, 1.2))


def test_galerkin_spectrum_is_the_volume_weighted_symmetric_range():
    cells = iron._mesh(two_radius_region(), 0.05)
    gram = iron._galerkin_interaction(cells)
    spectrum = iron.galerkin_spectrum(cells, gram)
    assert spectrum["volume_symmetry"] < 1e-12
    assert spectrum["minimum"] > -1e-12
    assert spectrum["maximum"] <= 1.0
    # G is unsymmetric because the 2*pi*r volume measure lives in the energy
    # form, so eigvalsh reads one triangle and reports a fold it does not have.
    raw = np.linalg.eigvalsh(np.asarray(gram) / iron._MU0)
    assert raw[0] < -0.05 < 1.0 < raw[-1]


def uniform(points, strength=0.01):
    return np.tile([0.0, strength], (len(points), 1))


def loop(points, current=1.0):
    bz, br = greens_bz_br(points[:, 0], points[:, 1], 0.05, 0.0)
    return current * np.column_stack([br, bz])


def sphere_cell_average_bound(cells, mu, inside):
    """Bound the centroid field error from uniform-sphere consistency defects.

    The exact uniform magnetisation is representable in the cell basis. Its
    polygon-cell residual, rather than a Hessian of the constant exact field,
    drives the discrete error. Resolve that residual in the volume-weighted
    eigenbasis and apply the triangle inequality to its centroid field.
    """
    count = len(cells.areas)
    volume = 2 * np.pi * cells.areas * cells.centroids[:, 0]
    scale = np.sqrt(np.tile(volume / volume.sum(), 2))
    unit = np.r_[np.zeros(count), np.ones(count)]
    average = iron._galerkin_interaction(cells) / iron._MU0
    point = iron._interaction(cells, cells.centroids, iron._PLAN) / iron._MU0
    weighted = average * scale[:, None] / scale[None, :]
    eigenvalues, modes = np.linalg.eigh((weighted + weighted.T) / 2)
    rows = count + np.flatnonzero(inside)
    defect = average @ unit - 2 * unit / 3
    modal_defect = modes.T @ (scale * defect)
    transfer = (point[rows] / scale[None, :]) @ modes
    point_defect = point[rows] @ unit - 2 / 3
    beta = 1 - 1 / mu
    denominator = 1 - beta * eigenvalues
    assert np.all(denominator > 0)
    propagated = np.sum(
        np.abs(transfer * modal_defect[None, :]) / denominator[None, :], axis=1
    )
    consistency = beta * np.max(np.abs(point_defect)) + beta**2 * propagated.max()
    roundoff = 128 * np.finfo(float).eps * (2 * count) / denominator.min()
    return consistency + roundoff


@pytest.mark.parametrize("mu", [1.0, 10.0, 100.0, 1000.0])
@pytest.mark.slow
@pytest.mark.timeout(900)
def test_uniform_sphere_matches_prototype(mu, capsys):
    result = iron.solve_magnetisation(
        sphere(), uniform, [0, 10], [mu, mu], cell_size=0.1
    )
    assert result.converged
    assert result.cell_count == 44
    assert result.iterations <= 1
    assert result.magnetisation.dtype == np.float64
    points = result._mesh.centroids
    total = uniform(points) + result.field(points)
    inside = np.linalg.norm(points, axis=1) < 0.3
    exact = 3 * mu / (mu + 2) * 0.01
    error = np.max(np.abs(total[inside, 1] / exact - 1))
    interior_bound = sphere_cell_average_bound(result._mesh, mu, inside)
    # The centroid field follows the volume-tested polygon consistency bound.
    # Exterior probes retain their independently recorded dipole precision.
    probes = np.array([[1.0, 0.0], [0.0, 1.0]])
    measured = (uniform(probes) + result.field(probes))[:, 1]
    fraction = (mu - 1) / (mu + 2)
    expected = 0.01 * np.array([1 - fraction / 8, 1 + fraction / 4])
    recorded = {
        1.0: [0.0, 0.0],
        10.0: [9.736427295514716e-07, 1.4865717440359916e-06],
        100.0: [1.2991625633063109e-06, 1.8395317286090673e-06],
        1000.0: [1.3394878717321035e-06, 1.8805106384300885e-06],
    }
    exterior_error = np.abs(measured / expected - 1)
    if mu == 1:
        np.testing.assert_array_equal(result.magnetisation, 0)
        np.testing.assert_array_equal(total, uniform(points))
    with capsys.disabled():
        print(
            f"\nsphere mu={mu:g}: cells={result.cell_count}, "
            f"iterations={result.iterations}, interior_exact={exact:.12g} T, "
            f"interior_max={error:.12g}, interior_bound={interior_bound:.12g}, "
            f"exterior_exact={expected.tolist()} T, "
            f"exterior_error={exterior_error.tolist()}",
            flush=True,
        )
    assert interior_bound <= 1e-5
    assert error <= interior_bound
    np.testing.assert_allclose(exterior_error, recorded[mu], rtol=0, atol=2e-10)


def shell_observation(mu, cell_size, capsys):
    started = perf_counter()
    result = iron.solve_magnetisation(
        shell(), loop, [0, 10], [mu, mu], cell_size=cell_size
    )
    assert result.converged
    assert result.iterations <= 1
    probes = np.array([[2.0, 0], [0, 2.0], [3.0, 1.0]])
    air = loop(probes)
    total = air + result.field(probes)
    shielding = np.linalg.norm(air, axis=1) / np.linalg.norm(total, axis=1)
    exact = ((2 * mu + 1) * (mu + 2) - 2 * (mu - 1) ** 2 * 0.9**3) / (9 * mu)
    error = np.abs(shielding / exact - 1)
    recorded = {
        (10, 0.04): [1.486, 1.486, 1.487],
        (10, 0.02): [1.487, 1.487, 1.487],
        (100, 0.04): [6.846, 6.821, 6.861],
        (100, 0.02): [6.872, 6.868, 6.879],
        (1000, 0.04): [59.327, 56.949, 60.219],
        (1000, 0.02): [59.463270578450675, 59.38148554001727, 59.91152091657584],
    }[mu, cell_size]
    wall = perf_counter() - started
    centres = result._mesh.centroids
    maximum_field = np.linalg.norm(loop(centres) + result.field(centres), axis=1).max()
    with capsys.disabled():
        print(
            f"\nshell mu={mu:g}: cell_size={cell_size:g}, "
            f"cells={result.cell_count}, iterations={result.iterations}, "
            f"shielding_exact={exact:.12g}, production={shielding.tolist()}, "
            f"prototype={recorded}, analytic_relative_error={error.tolist()}, "
            f"maximum_field={maximum_field:.12g} T, "
            f"wall_seconds={wall:.6f}",
            flush=True,
        )
    assert np.all(np.isfinite(shielding))
    assert np.all(shielding > 0)
    assert maximum_field < 10, "linear shell must stay inside its two-knot table"
    return error, result.cell_count, wall


@pytest.mark.parametrize("mu", [10, 100, 1000])
@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_closed_shell_refines_toward_exact_shielding(mu, capsys):
    started = perf_counter()
    coarse_error, coarse_count, _ = shell_observation(mu, 0.04, capsys)
    fine_error, fine_count, _ = shell_observation(mu, 0.02, capsys)
    order = np.log(coarse_error / fine_error) / np.log(2)
    with capsys.disabled():
        print(
            f"\nshell refinement mu={mu}: 0.04->0.02, "
            f"cells={coarse_count}->{fine_count}, order={order.tolist()}, "
            f"total_wall_seconds={perf_counter() - started:.6f}",
            flush=True,
        )
    assert fine_count > coarse_count
    assert np.all(fine_error < coarse_error), (
        "exact-shell error must fall at every probe"
    )
    if mu in (100, 1000):
        collocation_fine = {
            100: [0.004471449775339975, 0.005165328184125184, 0.0034921622218581083],
            1000: [0.027, 0.030, 0.020],
        }[mu]
        assert np.all(coarse_error / fine_error >= 2.5), (
            "halving the cell size must reduce every probe error at least 2.5-fold"
        )
        assert np.all(fine_error <= np.asarray(collocation_fine) + 0.005), (
            "fine-mesh error must stay within 0.5 percentage points of collocation"
        )


# The graded shell arm: spacing at the shell faces, the coarse limit away from
# them, and the cells the 0.1 m wall keeps across its thickness.
GRADED_FINE = 0.002
GRADED_COARSE = 0.0048
GRADED_CELLS_ACROSS = 20.0


def mesh_digest(cells):
    """Return a digest of the cell basis: every polygon, centroid and area."""
    digest = hashlib.sha256()
    for polygon in cells.polygons:
        digest.update(polygon.tobytes())
    digest.update(cells.centroids.tobytes())
    digest.update(cells.areas.tobytes())
    return digest.hexdigest()


def graded_shell_field(scale=1.0):
    """Return the shell's grading, optionally coarsened by ``scale``."""
    return iron.graded_cell_size(
        [0.9, 1.0],
        [-1.0, 1.0],
        GRADED_FINE * scale,
        GRADED_COARSE * scale,
        cells_across=GRADED_CELLS_ACROSS,
    )


def test_uniform_cell_size_reproduces_the_recorded_grid():
    # These digests pin every polygon, centroid and area of the uniform grid,
    # so any perturbation of the default mesh changes them.
    recorded = {
        0.1: (46, "0a354c798c78a034dfdb0a729c1778689309dd36a9811bfd510a551386c313be"),
        0.04: (228, "aa787e3776037d958c92c61754003913177d66f63719b18a9a573a8c97aee7ec"),
    }
    region = shell()
    for size, (count, digest) in recorded.items():
        cells = iron._mesh(region, size)
        assert len(cells.polygons) == count
        assert mesh_digest(cells) == digest


def test_graded_cell_size_grades_away_from_named_surfaces():
    field = graded_shell_field()
    assert field.radial(0.9) == pytest.approx(GRADED_FINE)
    assert field.radial(1.0) == pytest.approx(GRADED_FINE)
    # The 0.1 m shell wall keeps at least the prescribed cells across its
    # thickness, and never coarsens past the coarse limit.
    wall = min(GRADED_COARSE, 0.1 / GRADED_CELLS_ACROSS)
    assert field.radial(0.95) == pytest.approx(wall)
    assert 0.1 / field.radial(0.95) >= GRADED_CELLS_ACROSS - 1e-9
    # Far inside the bore the spacing coarsens to the coarse limit.
    assert field.radial(0.5) == pytest.approx(GRADED_COARSE)
    assert field.vertical(0.0) == pytest.approx(GRADED_COARSE)
    assert field.scaled(0.5).radial(0.95) == pytest.approx(0.5 * wall)
    with pytest.raises(ValueError):
        iron.graded_cell_size([], [-1.0, 1.0], 0.002, 0.02)
    with pytest.raises(ValueError):
        iron.graded_cell_size([0.9, 1.0], [-1.0, 1.0], 0.03, 0.02)
    with pytest.raises(ValueError):
        iron.graded_cell_size([0.9, 1.0], [-1.0, 1.0], 0.002, 0.02, growth=1.0)


def test_graded_mesh_resolves_the_shell_wall_and_tiles_it():
    field = graded_shell_field()
    cells = iron._mesh(shell(), field)
    axis = iron._axis(0.9, 1.0, field.radial)
    assert np.max(np.diff(axis)) <= 0.1 / GRADED_CELLS_ACROSS + 1e-12
    assert cells.areas.sum() == pytest.approx(shell().area, abs=1e-9)
    merged = shapely.union_all([shapely.Polygon(p) for p in cells.polygons])
    assert shell().symmetric_difference(merged).area < 1e-14
    assert all(
        shapely.Polygon(p).contains(shapely.Point(c))
        for p, c in zip(cells.polygons, cells.centroids)
    )


def graded_shell_error(field, capsys):
    """Return the exact-shielding relative error at the shell's three probes."""
    started = perf_counter()
    result = iron.solve_magnetisation(
        shell(), loop, [0, 10], [1000, 1000], cell_size=field
    )
    wall = perf_counter() - started
    assert result.converged
    probes = np.array([[2.0, 0], [0, 2.0], [3.0, 1.0]])
    air = loop(probes)
    total = air + result.field(probes)
    shielding = np.linalg.norm(air, axis=1) / np.linalg.norm(total, axis=1)
    mu = 1000.0
    exact = ((2 * mu + 1) * (mu + 2) - 2 * (mu - 1) ** 2 * 0.9**3) / (9 * mu)
    error = np.abs(shielding / exact - 1)
    with capsys.disabled():
        print(
            f"\ngraded shell: cells={result.cell_count}, "
            f"iterations={result.iterations}, "
            f"shielding={shielding.tolist()}, "
            f"analytic_relative_error={error.tolist()}, "
            f"wall_seconds={wall:.6f}",
            flush=True,
        )
    return error, result.cell_count


@pytest.mark.slow
# Both arms assemble a dense cell interaction: the pinned grading measured
# 3660 s of assembly plus 237 s of solve at 13410 cells, and the doubled arm
# 566 s plus 26 s at 4017 cells, on 16 CPU threads. The bound leaves room for
# a slower node without letting a hung run hold the lane indefinitely.
@pytest.mark.timeout(7200)
def test_graded_shell_reaches_half_percent_where_its_doubled_arm_misses(capsys):
    error, count = graded_shell_error(graded_shell_field(), capsys)
    doubled, doubled_count = graded_shell_error(graded_shell_field(2.0), capsys)
    assert doubled_count < count
    assert np.all(error <= 0.005), (
        "the graded Galerkin solve must reach 0.5 percent at every probe"
    )
    assert np.any(doubled > 0.005), (
        "doubling the cell-size field through the shell must miss 0.5 percent"
    )


def test_mesh_merges_slivers_without_losing_material():
    region = shapely.Polygon([(1, 0), (1.93, 0), (1.43, 0.73), (1, 0.73)])
    cells = iron._mesh(region, 0.1)
    merged = shapely.union_all([shapely.Polygon(p) for p in cells.polygons])
    assert region.symmetric_difference(merged).area < 1e-14
    assert cells.areas.min() >= 0.15 * 0.1**2 * (1 - 1e-12)
    assert all(
        shapely.Polygon(p).contains(shapely.Point(c))
        for p, c in zip(cells.polygons, cells.centroids)
    )


def test_clipped_sphere_has_no_collapsed_sheet_edges():
    cells = iron._mesh(sphere(), 0.1)
    edges = cell_edges(cells.polygons)
    lengths = np.hypot(edges.end_r - edges.start_r, edges.end_z - edges.start_z)
    assert np.all(lengths > 0)


@pytest.fixture(scope="module")
def west_iron_region():
    """Read every iron segment at the source manifest's dictionary pin."""
    from nova.imas.machine import StaticMachineDescription

    manifest_path = Path(
        os.environ.get(
            "NOVA_WEST_SOURCE_MANIFEST",
            "/home/ITER/mcintos/Code/imas-efit/tests/data-manifest.json",
        )
    )
    if not manifest_path.is_file():
        pytest.skip("WEST source manifest is not mounted")
    manifest = json.loads(manifest_path.read_text())
    row = next(
        row for row in manifest["machine_descriptions"] if row["key"] == "west-dd4-1-0"
    )
    source = manifest_path.parent.parent / row["target"]
    machine = StaticMachineDescription.read_iron_core(
        f"imas:hdf5?path={source}", dd_version=row["dd_version"]
    )
    assert len(machine.iron_segments) == 6
    return shapely.union_all(
        [
            shapely.Polygon(np.column_stack((segment.outline.r, segment.outline.z)))
            for segment in machine.iron_segments
        ]
    )


@pytest.mark.parametrize("size", [0.08, 0.057, 0.04])
def test_west_mesh_preserves_iron_and_collocation_clearance(
    west_iron_region, size, capsys
):
    cells = iron._mesh(west_iron_region, size)
    polygons = [shapely.Polygon(p) for p in cells.polygons]
    union_error = west_iron_region.symmetric_difference(
        shapely.union_all(polygons)
    ).area
    clearances = np.array(
        [
            shapely.Point(centre).distance(polygon.boundary)
            for polygon, centre in zip(polygons, cells.centroids, strict=True)
        ]
    )
    assert all(
        polygon.contains(shapely.Point(centre))
        for polygon, centre in zip(polygons, cells.centroids, strict=True)
    )
    assert union_error == 0
    assert clearances.min() >= 0.01 * size
    with capsys.disabled():
        print(
            f"\nWEST mesh: cell_size={size:g}, cells={len(polygons)}, "
            f"union_error={union_error:g}, min_clearance={clearances.min():.12g} m",
            flush=True,
        )


def test_mesh_merges_thin_plate_without_losing_material(capsys):
    size = 0.1
    thickness = 0.03 * size
    region = shapely.box(1, 0, 2, thickness)
    cells = iron._mesh(region, size)
    polygons = [shapely.Polygon(p) for p in cells.polygons]
    assert region.symmetric_difference(shapely.union_all(polygons)).area == 0
    clearance = min(
        shapely.Point(centre).distance(polygon.boundary)
        for polygon, centre in zip(polygons, cells.centroids, strict=True)
    )
    assert all(
        polygon.contains(shapely.Point(centre))
        for polygon, centre in zip(polygons, cells.centroids, strict=True)
    )
    assert clearance >= 0.01 * size
    with capsys.disabled():
        print(
            f"\nthin plate: thickness={thickness:g} m, cells={len(polygons)}, "
            f"min_clearance={clearance:.12g} m",
            flush=True,
        )


def test_mesh_preserves_holes_and_refuses_isolated_slivers():
    region = shapely.box(1, 0, 1.2, 0.2).difference(shapely.box(1.04, 0.04, 1.06, 0.06))
    cells = iron._mesh(region, 0.1)
    merged = shapely.union_all([shapely.Polygon(p) for p in cells.polygons])
    assert region.symmetric_difference(merged).area < 1e-14
    with pytest.raises(ValueError, match="sliver"):
        iron._mesh(shapely.box(1, 0, 1.001, 0.001), 0.1)


def nonlinear_law():
    b = np.array([0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 2.0, 6.0])
    return b, 215 + 1400 * b


def test_material_is_monotone_and_preserves_origin():
    b, mu = nonlinear_law()
    law = tuple(jnp.asarray(x) for x in iron._fit_law(b, mu))
    sample = jnp.linspace(1e-8, 8, 2001)

    def h(value):
        return value * (1 / iron._MU0 - iron._coefficient(value, *law))

    derivative = jax.vmap(jax.grad(h))(sample)
    assert np.all(np.isfinite(derivative))
    assert float(derivative.min()) > 0
    np.testing.assert_allclose(
        iron._coefficient(jnp.asarray(b), *law),
        (mu - 1) / (iron._MU0 * mu),
        rtol=2e-15,
    )
    at_zero = iron._coefficient(jnp.asarray(0.0), *law)
    np.testing.assert_allclose(at_zero, (215 - 1) / (iron._MU0 * 215))
    # Positive samples alone do not imply a positive differential material law.
    with pytest.raises(ValueError, match="differential permeability"):
        iron._fit_law([0, 1, 2], [2, 2, 10])


def assert_material_interpolation(b, mu):
    """Check polynomial joins and the differential law used by Newton."""
    knots, coefficients, ends = iron._fit_law(b, mu)
    polynomial = PPoly(coefficients, knots)
    expected = b / (iron._MU0 * mu)
    np.testing.assert_allclose(polynomial(b), expected, rtol=8e-15, atol=0)
    # Independent origin tangent from the tabulated permeability.
    assert coefficients[2, 0] == 1 / (iron._MU0 * mu[0])
    # Evaluate both sides at each exact join, including inserted breakpoints.
    widths = np.diff(knots)
    a, q, slope, value = coefficients
    right_value = ((a * widths + q) * widths + slope) * widths + value
    right_slope = (3 * a * widths + 2 * q) * widths + slope
    np.testing.assert_allclose(right_value[:-1], value[1:], rtol=8e-15, atol=0)
    np.testing.assert_allclose(right_slope[:-1], slope[1:], rtol=8e-14, atol=0)
    np.testing.assert_allclose(right_slope[-1], 1 / iron._MU0, rtol=8e-14)
    np.testing.assert_allclose(polynomial(b[-1]), expected[-1], rtol=8e-15)
    law = tuple(jnp.asarray(x) for x in (knots, coefficients, ends))

    def h(field):
        return field * (1 / iron._MU0 - iron._coefficient(field, *law))

    # Sample every polynomial, even a very short ramp, and the saturated tail.
    sample = np.concatenate(
        [
            np.linspace(start, stop, 201)
            for start, stop in zip(knots[:-1], knots[1:], strict=True)
        ]
        + [np.linspace(b[-1], 2 * b[-1], 201)]
    )
    differential = np.asarray(jax.vmap(jax.grad(h))(jnp.asarray(sample)))
    assert np.isfinite(differential).all()
    assert differential.min() > 0
    # Zero-magnitude branch check: the production branch uses its held origin.
    assert float(jax.grad(h)(0.0)) == pytest.approx(ends[0], rel=2e-14)
    print(
        f"material knots={len(b)}, fitted_knots={len(knots)}, "
        f"origin_slope={coefficients[2, 0]:.12g}, "
        f"min_dH_dB={differential.min():.12g}"
    )
    return knots


@pytest.fixture(scope="module")
def west_material(west):
    """Read the unchanged CEA table from its DD-pinned machine description."""
    from nova.imas.machine import StaticMachineDescription

    source, dd_version, _ = west
    machine = StaticMachineDescription.read_iron_core(source, dd_version=dd_version)
    assert len(machine.iron_segments) == 6
    return machine.iron_segments[0].material


def test_west_cea_material_interpolation(west_material):
    material = west_material
    b, mu = map(np.asarray, (material.b_field, material.permeability_relative))
    assert mu[0] == pytest.approx(215.11019, rel=1e-14)
    assert mu[1] > mu[0]
    knots = assert_material_interpolation(b, mu)
    assert len(knots) > len(b)


def test_west_cea_last_table_interval_matches_reference(west_material):
    """Pin the final table cubic independently of the saturation continuation."""
    knots, coefficients, _ = iron._fit_law(
        west_material.b_field, west_material.permeability_relative
    )
    np.testing.assert_array_equal(knots[(knots >= 5) & (knots <= 6)], [5, 6])
    np.testing.assert_allclose(
        PPoly(coefficients, knots)(np.linspace(5, 6, 5)),
        [
            2342561.5433828533,
            2554288.785523162,
            2774538.441967889,
            2977743.1965653542,
            3138335.7331638793,
        ],
        rtol=1e-14,
    )


def assert_saturated_material(b, mu):
    """Pin the tail-only blend, its bound and its joins to the exact table."""
    b, mu = np.asarray(b, dtype=float), np.asarray(mu, dtype=float)
    knots, coefficients, ends = iron._fit_law(b, mu)
    law = tuple(jnp.asarray(x) for x in (knots, coefficients, ends))
    vacuum = 1 / iron._MU0
    end_slope = vacuum / mu[-1]
    h = b / (iron._MU0 * mu)
    last_magnetisation = (vacuum - end_slope) * b[-1]
    expected_width = 0.02 * (
        iron._MU0 * last_magnetisation if last_magnetisation > 0 else b[-1]
    )
    width = knots[-1] - b[-1]
    expected = (vacuum - end_slope) * (b[-1] + width / 2)
    assert expected <= 1.01 * last_magnetisation
    assert ends[1] <= 1.01 * last_magnetisation
    assert width <= expected_width
    assert width == pytest.approx(expected_width, rel=2e-12)
    sample = jnp.asarray(
        np.r_[np.linspace(b[-1], knots[-1], 257), np.linspace(knots[-1], 100, 257)]
    )
    magnetisation = sample * iron._coefficient(sample, *law)
    offset = np.minimum(np.asarray(sample) - b[-1], width)
    reference = (vacuum - end_slope) * (b[-1] + offset - offset**2 / (2 * width))
    np.testing.assert_allclose(magnetisation, reference, rtol=3e-15, atol=1e-9)
    assert np.min(np.diff(magnetisation)) >= -16 * np.finfo(float).eps * max(
        1, expected
    )
    assert float(magnetisation.max()) <= expected * (1 + 4e-15) + 1e-9
    assert float(magnetisation.max()) <= (
        1.01 * last_magnetisation * (1 + 4e-15) + 1e-9
    )
    np.testing.assert_allclose(magnetisation[257:], expected, rtol=3e-15, atol=1e-9)

    def field_strength(field):
        return field * (1 / iron._MU0 - iron._coefficient(field, *law))

    derivative = jax.vmap(jax.grad(field_strength))
    slopes = np.asarray(derivative(sample))
    assert slopes.min() > 0
    np.testing.assert_allclose(
        slopes, end_slope + (vacuum - end_slope) * offset / width, rtol=2e-12
    )
    for join, slope in [(b[-1], end_slope), (knots[-1], vacuum)]:
        sides = jnp.asarray([np.nextafter(join, 0), join, np.nextafter(join, np.inf)])
        np.testing.assert_allclose(derivative(sides), slope, rtol=2e-10)
    np.testing.assert_allclose(
        jax.vmap(field_strength)(jnp.asarray(b)), h, rtol=2e-12, atol=1e-9
    )
    polynomial = PPoly(coefficients, knots)
    assert polynomial.derivative()(b[-1]) == pytest.approx(end_slope, rel=1e-13)
    assert polynomial.derivative()(knots[-1]) == pytest.approx(vacuum, rel=1e-13)
    rise_fraction = expected / last_magnetisation - 1 if last_magnetisation else 0
    print(
        f"saturation B_table={b[-1]:g} T, blend_width={width:.12g} T, "
        f"M_asymptote={expected:.12g} A/m, "
        f"rise_fraction={rise_fraction:.12g}, "
        f"min_dH_dB={slopes.min():.12g}"
    )


def test_west_cea_material_saturates(west_material):
    assert_saturated_material(
        west_material.b_field, west_material.permeability_relative
    )


@pytest.mark.parametrize(
    "b, mu",
    [([0, 1, 2], [10, 20, 2]), ([0, 1], [2, 1000]), ([0, 10], [1, 1])],
)
def test_synthetic_material_saturates(b, mu):
    assert_saturated_material(b, mu)


@pytest.mark.parametrize("mu", [1.0, 10.0, 1000.0, 3000.0])
def test_two_knot_material_is_linear_through_table(mu):
    knots, coefficients, ends = iron._fit_law([0, 10], [mu, mu])
    polynomial = PPoly(coefficients, knots)
    sample = np.linspace(0, 10, 1001)
    np.testing.assert_allclose(
        polynomial(sample), sample / (iron._MU0 * mu), rtol=1e-14
    )
    np.testing.assert_allclose(
        polynomial.derivative()(sample), 1 / (iron._MU0 * mu), rtol=1e-14
    )
    assert knots[1] == 10, "saturation must add no breakpoint inside the table"


def test_material_refuses_unrepresentable_split_width():
    b = np.array([0.0, 1.0, 1.0 + 4 * np.finfo(float).eps])
    h = 1 / (iron._MU0 * 2)
    mu = [2.0, 2.0, b[-1] / (iron._MU0 * np.nextafter(h, np.inf))]
    with pytest.raises(ValueError, match="split width is not representable"):
        iron._fit_law(b, mu)


def test_material_refuses_unrepresentable_tail_width():
    mu = np.nextafter(1.0, np.inf)
    with pytest.raises(ValueError, match="tail blend width is not representable"):
        iron._fit_law([0.0, 1.0], [mu, mu])


@pytest.mark.parametrize(
    "b, mu",
    [([0, 1], [2, 1000]), ([0, 1, 2], [10, 2, 3.9])],
)
def test_material_accepts_steep_endpoint_tangents(b, mu):
    b, mu = np.asarray(b, dtype=float), np.asarray(mu, dtype=float)
    h = b / (iron._MU0 * mu)
    ratios = (1 / (iron._MU0 * mu[[0, -1]])) / (np.diff(h) / np.diff(b))[[0, -1]]
    assert ratios.max() > 10
    assert_material_interpolation(b, mu)


@pytest.mark.parametrize(
    "b, mu",
    [([1, 2], [2, 2]), ([0, 0], [2, 2]), ([0, 1], [1, np.nan]), ([0, 1], [0.5, 2])],
)
def test_material_refuses_invalid_tables(b, mu):
    with pytest.raises(ValueError, match="B-H table"):
        iron._fit_law(b, mu)


def test_differential_jacobian_is_finite_at_zero():
    law = iron._fit_law([0, 1], [10, 10])
    operands = tuple(
        jnp.asarray(x) for x in (np.eye(4) * iron._MU0 * 0.5, np.zeros(4), *law)
    )
    jacobian = jax.jacfwd(iron._residual)(jnp.zeros(4), operands)
    np.testing.assert_allclose(jacobian, np.eye(4) * 0.55)


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_nonlinear_shell_uses_differential_newton(capsys):
    b, mu = nonlinear_law()
    result = iron.solve_magnetisation(
        shell(),
        lambda p: loop(p, current=2e6),
        b,
        mu,
        cell_size=0.04,
        max_iterations=10,
    )
    history = np.asarray(result.residual_history)
    assert history.size >= 3
    # For quadratic convergence this ratio equals the preceding contraction
    # and tends to zero; a fixed linear contraction instead gives one.
    quadratic_ratio = history[-1] * history[-3] / history[-2] ** 2
    observed_order = np.log(history[-1] / history[-2]) / np.log(
        history[-2] / history[-3]
    )
    centres = result._mesh.centroids
    total = loop(centres, current=2e6) + result.field(centres)
    maximum_field = np.linalg.norm(total, axis=1).max()
    with capsys.disabled():
        print(
            f"\nnonlinear shell: converged={result.converged}, "
            f"iterations={result.iterations}, residual={result.residual_history}, "
            f"quadratic_ratio={quadratic_ratio:.12g}, "
            f"observed_order={observed_order:.12g}, "
            f"maximum_field={maximum_field:.12g} T, "
            f"mu_range={result.permeability_relative.min():.6g}-"
            f"{result.permeability_relative.max():.6g}",
            flush=True,
        )
    assert result.converged
    assert maximum_field < b[-1], "shell must stay inside the unchanged table fit"
    assert result.iterations == 3
    assert result.regularisation_history == (0.0, 0.0, 0.0)
    assert quadratic_ratio < 0.1, "late residual contractions must accelerate"
    assert result.residual_history[-1] < 1e-8
    assert np.all(np.diff(result.residual_history) < 0)


def test_update_operands_and_factor_are_runtime_arguments():
    law = iron._fit_law([0, 1], [10, 10])
    operands = tuple(
        jnp.asarray(x) for x in (np.eye(6) * iron._MU0 * 0.5, np.ones(6) * 0.01, *law)
    )
    state = jnp.zeros(6)
    factor = iron._factor(state, operands)
    lowered = iron._update.lower(state, operands, factor, jnp.asarray(1.0))
    hlo = lowered.compiler_ir(dialect="hlo").as_hlo_text()
    assert "f64[6,6]{1,0} parameter(" in hlo
    assert "f64[6]{0} parameter(" in hlo
    assert "f64[6,6]{1,0} constant(" not in hlo
    result, residual = iron._update(state, operands, factor, jnp.asarray(1.0))
    assert float(jnp.linalg.norm(residual)) < 1e-10
    moved = (operands[0], operands[1] * 2, *operands[2:])
    shifted, _ = iron._update(state, moved, factor, jnp.asarray(1.0))
    np.testing.assert_allclose(shifted, 2 * result)
    damped, _ = iron._update(state, moved, factor, jnp.asarray(0.5))
    np.testing.assert_allclose(damped, result)


def test_regularised_newton_crosses_ill_conditioned_material_stall(monkeypatch, capsys):
    # A cell-volume similarity scaling of a symmetric response makes the
    # differential system ill-conditioned without changing its eigenvalues.
    response = (
        np.array(
            [
                [
                    0.27109626211628385,
                    6.215590257990723,
                    0.605505275409036,
                    -28.29345763919621,
                ],
                [
                    0.16973579554603527,
                    -0.5154273387446999,
                    3.2520303434762816,
                    10.607063515488663,
                ],
                [
                    6.038927604842041e-7,
                    0.00011876963403776738,
                    0.9925358710780197,
                    -0.007598651820290013,
                ],
                [
                    -0.0034226449016746085,
                    0.046987238944372414,
                    -0.9216594329649704,
                    -0.19293680537499014,
                ],
            ]
        )
        * iron._MU0
    )
    external = (
        np.array(
            [
                0.016291980616101504,
                -0.01907815806338487,
                -0.025975777223539,
                0.047051923861125396,
            ]
        )
        .reshape(2, 2)
        .T
    )
    monkeypatch.setattr(iron, "_galerkin_interaction", lambda *args: response)
    monkeypatch.setattr(iron, "_average_external", lambda cells, callback: external)
    b, mu = nonlinear_law()
    operands = tuple(
        jnp.asarray(x)
        for x in (response, external.T.reshape(-1), *iron._fit_law(b, mu))
    )
    condition = np.linalg.cond(jax.jacfwd(iron._residual)(jnp.zeros(4), operands))
    assert condition > 1e4
    result = iron.solve_magnetisation(
        shapely.box(1, 0, 2, 2),
        lambda points: external,
        b,
        mu,
        cell_size=1,
        max_iterations=40,
    )
    with capsys.disabled():
        print(
            f"\nill-conditioned material: condition={condition:.12g}, "
            f"converged={result.converged}, iterations={result.iterations}, "
            f"residual={result.residual_history}, "
            f"lambda={result.regularisation_history}, ratios={result.reduction_ratios}",
            flush=True,
        )
    assert result.converged
    assert result.residual_history[-1] < 1e-8
    assert any(value > 0 for value in result.regularisation_history)
    assert result.regularisation_history[-1] == 0
    assert all(value > 0.25 for value in result.reduction_ratios)
    assert (
        len(result.regularisation_history)
        == len(result.reduction_ratios)
        == len(result.step_types)
        == result.iterations
    )
    assert all(
        kind == ("newton" if damping == 0 else "regularised")
        for damping, kind in zip(
            result.regularisation_history, result.step_types, strict=True
        )
    )


def test_material_restart_preserves_component_order_and_checks_shape(monkeypatch):
    response = np.eye(4) * iron._MU0 * 0.5
    monkeypatch.setattr(iron, "_galerkin_interaction", lambda *args: response)
    monkeypatch.setattr(iron, "_average_external", lambda cells, callback: external)
    region = shapely.box(1, 0, 2, 2)
    initial = np.array([[100.0, -200.0], [300.0, -400.0]])
    external = np.array([[0.01, 0.02], [-0.03, 0.04]])
    b, mu = [0, 1, 10], [10, 10, 10]
    result = iron.solve_magnetisation(
        region,
        lambda points: external,
        b,
        mu,
        cell_size=1,
        initial_magnetisation=initial,
        max_iterations=0,
    )
    np.testing.assert_array_equal(result.magnetisation, initial)
    operands = tuple(
        jnp.asarray(x)
        for x in (response, external.T.reshape(-1), *iron._fit_law(b, mu))
    )
    expected = np.linalg.norm(
        iron._residual(jnp.asarray(initial.T.reshape(-1)), operands)
    ) / (np.linalg.norm(external) / iron._MU0)
    assert result.residual_history == pytest.approx((expected,))
    assert not result.converged
    for invalid in (np.zeros((4, 1)), np.full((2, 2), np.nan)):
        with pytest.raises(ValueError, match="initial_magnetisation"):
            iron.solve_magnetisation(
                region,
                lambda points: external,
                b,
                mu,
                cell_size=1,
                initial_magnetisation=invalid,
            )


@pytest.mark.parametrize(
    "region,size",
    [
        (shapely.box(1, 0, 1.7, 0.2), 0.3),
        (shapely.box(4.78, -0.7, 4.81, 0.7), 0.05),
        (
            shapely.Point(0, 0)
            .buffer(0.5, 8)
            .intersection(shapely.box(0, -0.5, 0.5, 0.5)),
            0.2,
        ),
    ],
)
def test_cell_average_interaction_is_reciprocal_and_energy_bounded(region, size):
    cells = iron._mesh(region, size)
    gram = iron._galerkin_interaction(cells)
    volume = np.tile(2 * np.pi * cells.areas * cells.centroids[:, 0], 2)
    scale = np.sqrt(volume)
    weighted = gram * scale[:, None] / scale[None, :] / iron._MU0
    spectrum = np.linalg.eigvalsh((weighted + weighted.T) / 2)
    assert spectrum[0] >= -2e-7, spectrum
    assert spectrum[-1] <= 1 + 2e-7, spectrum


def energy_asymmetry(polygons, order=24):
    """Return ||E-E^T||/||E|| of the energy matrix before it is symmetrised."""
    from nova.biot.tiledassembly import galerkin_cell_energy

    energy, _ = galerkin_cell_energy(
        tuple(p * iron._SHEET_LENGTH_SCALE for p in polygons),
        plan=iron._PLAN,
        order=order,
    )
    return np.linalg.norm(energy - energy.T) / np.linalg.norm(energy)


ASYMMETRY_TOLERANCE = 1e-12


def report_energy_asymmetry(label, cells, order, capsys):
    defect = energy_asymmetry(cells.polygons, order)
    with capsys.disabled():
        print(
            f"\n{label} cells={len(cells.centroids)} quadrature order={order} "
            f"pre-symmetrisation asymmetry={defect:.6e}",
            flush=True,
        )
    return defect


@pytest.mark.parametrize("order", [8, 16, 24])
def test_sphere_pre_symmetrisation_energy_asymmetry(order, capsys):
    defect = report_energy_asymmetry(
        "sphere0.1", iron._mesh(sphere(), 0.1), order, capsys
    )
    assert defect < ASYMMETRY_TOLERANCE, (
        f"pre-symmetrisation reciprocity defect {defect}"
    )


@pytest.mark.parametrize("order", [8, 16])
def test_shell_pre_symmetrisation_energy_asymmetry(order, capsys):
    defect = report_energy_asymmetry(
        "shell0.04", iron._mesh(shell(), 0.04), order, capsys
    )
    assert defect < ASYMMETRY_TOLERANCE, (
        f"pre-symmetrisation reciprocity defect {defect}"
    )


def test_cell_average_external_uses_axisymmetric_volume():
    cells = iron._mesh(shapely.box(1, 0, 2, 1), 1)
    observed = []

    def field(points):
        observed.append(points.copy())
        return points.copy()

    average = iron._average_external(cells, field)
    np.testing.assert_allclose(average, [[14 / 9, 0.5]], rtol=2e-15)
    assert len(observed[0]) > len(cells.centroids)


def test_mutual_self_block_converges_with_logarithmic_quadrature():
    from nova.biot.tiledassembly import galerkin_cell_interaction

    polygon = np.array([[1.0, 0.0], [1.3, 0.0], [1.3, 0.2], [1.0, 0.2]])
    matrices = [
        galerkin_cell_interaction((polygon,), plan=iron._PLAN, order=order) / iron._MU0
        for order in (8, 16, 24, 32)
    ]
    errors = [np.linalg.norm(matrix - matrices[-1]) for matrix in matrices[:-1]]
    print(
        "self-block quadrature orders 8,16,24,32:",
        [matrix.tolist() for matrix in matrices],
        "errors:",
        errors,
    )
    assert errors[1] < errors[0]
    assert errors[2] < 2e-8


@pytest.mark.parametrize("fill", [1.0, lambda c: np.ones(len(c))])
def test_explicit_unit_fill_preserves_solid_solution(fill):
    arguments = (sphere(), uniform, [0, 1, 2], [10, 12, 8])
    solid = iron.solve_magnetisation(*arguments, cell_size=0.1)
    explicit = iron.solve_magnetisation(
        *arguments, cell_size=0.1, fill_fraction=fill, cross_field_factor=0.4
    )
    for attribute in ("magnetisation", "permeability_relative", "residual_history"):
        np.testing.assert_array_equal(
            getattr(explicit, attribute), getattr(solid, attribute)
        )
    probes = np.array([[1.0, 0.2], [0.0, 1.0]])
    np.testing.assert_array_equal(explicit.field(probes), solid.field(probes))


def test_cell_fill_and_cross_field_match_linear_tensor(monkeypatch):
    """Independent two-cell constitutive solution checks both component orders."""
    gram = iron._MU0 * np.array(
        [
            [0.4, 0.03, 0.01, -0.02],
            [0.02, 0.5, 0.04, 0.01],
            [0.01, 0.02, 0.3, 0.04],
            [-0.01, 0.01, 0.03, 0.6],
        ]
    )
    external = np.array([[0.01, 0.02], [-0.03, 0.04]])
    fill = np.array([0.2, 0.6])
    cross = np.array([[0.4, 0.0], [0.0, 0.3]])
    mu = 50.0
    # Eliminating the iron's internal field gives a diagonal effective
    # susceptibility multiplying the toroidal-mean total field.
    beta = 1 - 1 / mu
    effective = (fill[:, None] * beta / iron._MU0) / (
        1 - beta * (1 - fill[:, None]) * (1 - cross)
    )
    effective = effective.T.reshape(-1)
    expected = (
        np.linalg.solve(
            np.eye(4) - effective[:, None] * gram, effective * external.T.reshape(-1)
        )
        .reshape(2, -1)
        .T
    )
    monkeypatch.setattr(iron, "_galerkin_interaction", lambda *args: gram)
    monkeypatch.setattr(iron, "_average_external", lambda *args: external)
    result = iron.solve_magnetisation(
        shapely.box(1, 0, 2, 2),
        uniform,
        [0, 10],
        [mu, mu],
        cell_size=1,
        fill_fraction=lambda c: fill,
        cross_field_factor=lambda c: cross,
    )
    assert result.converged and result.iterations == 1
    np.testing.assert_allclose(result.magnetisation, expected, rtol=1e-12)
    np.testing.assert_allclose(
        result.iron_magnetisation, expected / fill[:, None], rtol=1e-12
    )
    np.testing.assert_allclose(result.permeability_relative, mu, rtol=1e-12)
    np.testing.assert_array_equal(result.fill_fraction, fill)
    np.testing.assert_array_equal(result.cross_field_factor, cross)


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("fill_fraction", 0),
        ("fill_fraction", 1.01),
        ("fill_fraction", np.nan),
        ("fill_fraction", [0.2, 0.3]),
        ("cross_field_factor", -0.1),
        ("cross_field_factor", 1.01),
        ("cross_field_factor", [0.4]),
    ],
)
def test_cell_material_refuses_invalid_values(keyword, value, monkeypatch):
    def forbidden(*args):
        raise AssertionError("invalid material reached expensive interaction assembly")

    monkeypatch.setattr(iron, "_galerkin_interaction", forbidden)
    with pytest.raises(ValueError, match=keyword):
        iron.solve_magnetisation(
            shapely.box(1, 0, 2, 1),
            uniform,
            [0, 1],
            [50, 50],
            cell_size=1,
            **{keyword: value},
        )


def test_cross_field_gain_keeps_linear_reference():
    """The local gain is necessary even without any cell interaction assembly."""
    mu, fill, cross = 50.0, 0.2, 0.4
    beta = 1 - 1 / mu
    external = np.array([0.01, 0.02])
    gain = np.full((2, 1), (1 - fill) / fill * (1 - cross))
    effective = fill * beta / iron._MU0 / (1 - beta * (1 - fill) * (1 - cross))
    reference = jnp.asarray(effective * external)
    operands = tuple(
        jnp.asarray(value)
        for value in (
            np.zeros((2, 2)),
            external,
            *iron._fit_law([0, 10], [mu, mu]),
            np.array([fill]),
            gain,
        )
    )
    np.testing.assert_allclose(iron._residual(reference, operands), 0, atol=2e-10)
    without_gain = (*operands[:6], jnp.zeros_like(operands[6]))
    assert np.linalg.norm(iron._residual(reference, without_gain)) > (
        0.1 * np.linalg.norm(reference)
    )


def test_comparisons_whole_set_row_concatenates_the_groups():
    """The whole-set row is one field over every group, not a map subtraction."""
    from scripts.iron_limb_production.outline import comparisons

    groups = {"a": np.zeros((2, 1)), "b": np.zeros((2, 1))}
    fields = {
        "true": {
            0.04: {"a": np.array([[1.0], [2.0]]), "b": np.array([[3.0], [4.0]])},
            0.08: {"a": np.array([[1.5], [2.0]]), "b": np.array([[3.0], [4.0]])},
        },
        "stored": {
            0.04: {"a": np.array([[1.0], [2.0]]), "b": np.array([[3.0], [1.0]])},
            0.08: {"a": np.array([[1.0], [2.0]]), "b": np.array([[3.0], [1.0]])},
        },
    }
    rows = {
        (row["group"], row["size_m"]): row
        for row in comparisons(fields, [0.08, 0.04], groups)
    }
    whole = rows[("all", 0.04)]
    expected = np.linalg.norm(np.array([0.0, 0.0, 0.0, 3.0])) / np.linalg.norm(
        np.array([1.0, 2.0, 3.0, 1.0])
    )
    assert whole["model_difference"] == pytest.approx(expected)
    assert rows[("a", 0.04)]["model_difference"] == 0.0
    assert whole["mesh_pair_difference"] == pytest.approx(
        np.linalg.norm(np.array([0.5, 0.0, 0.0, 0.0]))
        / np.linalg.norm(np.array([1.0, 2.0, 3.0, 4.0]))
    )


def test_true_outline_fill_fraction_exceeds_its_mesh_pair_difference():
    """Unit fill is refused: the saved in-vessel rows read 0.0834 against 0.0081.

    The fixture holds the 16 in-vessel field rows of the true outline at
    0.04 m and 0.08 m and of the unit-fill arm at 0.04 m, and the values are
    pinned to relative 2e-5 so the test runs away from the receipt path.
    """
    from scripts.iron_limb_production.outline import displacement

    fixture = Path(
        os.environ.get(
            "NOVA_WEST_OUTLINE_FIXTURE",
            Path(__file__).parent / "data" / "west-62751-control.npz",
        )
    )
    with np.load(fixture) as rows:
        fields = {key: rows[key] for key in ("true_fine", "true_coarse", "unit_fill")}
    measured = displacement(
        fields["true_fine"], fields["true_coarse"], fields["unit_fill"]
    )
    assert measured["displacement"] == pytest.approx(0.083399, rel=2e-5), measured
    assert measured["mesh_pair_difference"] == pytest.approx(0.0081199, rel=2e-5), (
        measured
    )
    assert measured["displacement"] > measured["mesh_pair_difference"], measured
    assert measured["exceeds"], measured


def test_compare_only_recomputes_the_comparison_rows(tmp_path, monkeypatch):
    """The command-line entry rewrites the profile rows from the saved arrays."""
    from scripts.iron_limb_production import outline

    ground = np.zeros((16, 2))
    summary = {
        "sizes_m": [0.08, 0.04],
        "probe_groups": {"in_vessel": ground.tolist()},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    fields = {
        ("true", 0.04): np.tile([1.0, 0.0], (16, 1)),
        ("true", 0.08): np.tile([1.5, 0.0], (16, 1)),
        ("stored", 0.04): np.tile([1.0, 0.0], (16, 1)),
        ("stored", 0.08): np.tile([1.0, 0.0], (16, 1)),
    }
    for (key, size), field in fields.items():
        np.savez(tmp_path / f"west-{key}-{size:g}.npz", field=field)
    monkeypatch.setattr(
        "sys.argv", ["outline", "--output", str(tmp_path), "--compare-only"]
    )
    with pytest.raises(SystemExit) as raised:
        outline.main()
    assert raised.value.code == 0
    rows = json.loads((tmp_path / "summary.json").read_text())["west_comparison"]
    assert [row["group"] for row in rows] == ["in_vessel", "all"]
    for row in rows:
        assert row["size_m"] == 0.04
        assert row["model_difference"] == 0.0
        assert row["mesh_pair_difference"] == pytest.approx(0.5)
        assert not row["resolved"]


def test_compatibility_comparison_resolves_reference_scale():
    from scripts.iron_limb_production.compatibility import assert_compatible

    reference = np.array([0.0, 2e4])
    scale = np.max(np.abs(reference))
    assert_compatible(reference + 1e-16 * scale, reference)
    changed = reference.copy()
    changed[1] *= 1 + 1e-9
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        assert_compatible(changed, reference)


@pytest.mark.parametrize("size", [0.20, 0.16])
def test_linear_shell_spectrum_uses_its_volume_gram(size):
    """The affine B projection is reciprocal and bounded in its own metric."""
    cells = iron._mesh(iron.gate_shell(), size)
    operator = iron._galerkin_interaction(cells, basis="linear")
    spectrum = iron.galerkin_spectrum(cells, operator, basis="linear")
    print("linear shell spectrum", size, spectrum)
    assert operator.shape == (6 * len(cells.polygons),) * 2
    assert spectrum["volume_symmetry"] < 1e-12
    assert spectrum["minimum"] >= -1e-10
    assert spectrum["maximum"] <= 1 + 1e-10


def test_linear_material_projects_the_local_law_at_volume_nodes(monkeypatch):
    """Spatial variation reaches the material law before its Galerkin projection."""
    region = shapely.box(1, 0, 2, 1)
    cells = iron._mesh(region, 1.0)
    monkeypatch.setattr(
        iron, "_galerkin_interaction", lambda *args, **kwargs: np.zeros((6, 6))
    )
    law_b, law_mu = [0.0, 0.2, 1.0], [2.0, 4.0, 2.0]

    def external(points):
        return np.column_stack((0.02 + 0.01 * points[:, 0], 0.03 + 0.04 * points[:, 1]))

    result = iron.solve_magnetisation(
        region, external, law_b, law_mu, cell_size=1.0, basis="linear", tolerance=1e-12
    )
    geometry = iron.linear_magnetisation_geometry(cells.polygons)
    values = external(geometry["points"])
    coefficient = np.asarray(
        iron._coefficient(
            jnp.asarray(np.linalg.norm(values, axis=1)),
            *map(jnp.asarray, iron._fit_law(law_b, law_mu)),
        )
    )
    expected = np.linalg.solve(
        geometry["gram"][0],
        geometry["basis"].T
        @ (geometry["weights"][:, None] * values * coefficient[:, None]),
    )
    assert result.converged
    np.testing.assert_allclose(result.linear_coefficients[:, 0].T, expected, rtol=2e-13)
    np.testing.assert_allclose(result.magnetisation[0], expected[0], rtol=2e-13)
    assert np.linalg.norm(expected[1:]) > 1000
    with pytest.raises(ValueError, match=r"finite \(cells, 6\)"):
        iron.solve_magnetisation(
            region,
            external,
            law_b,
            law_mu,
            cell_size=1.0,
            basis="linear",
            initial_magnetisation=np.zeros((1, 2)),
        )


def test_linear_field_constant_mode_matches_closed_sheet_field():
    cells = iron._mesh(shapely.box(1, 0, 1.2, 0.2), 0.2)
    points = np.array([[0.2, 0.1], [2.0, 0.3], [0.0, 1.0]])
    response = iron.linear_cell_interaction(cells.polygons, points, plan=iron._PLAN)
    constant = iron._interaction(cells, points, iron._PLAN)
    np.testing.assert_allclose(response[:, [0, 3]], constant, rtol=1e-12, atol=1e-20)


def test_linear_volume_current_matches_closed_polygon_field():
    from nova.biot.polygonanalytic import polygon_analytic_greens
    from nova.biot.tiledassembly import _polygon_current_response

    polygon = np.array([[1.0, 0.0], [1.01, 0.0], [1.0, 0.01]])
    points = np.array([[1.001, 0.002], [1.005, 0.003], [2.0, 0.2], [0.0, 2.0]])
    expected = np.array(polygon_analytic_greens(*points.T, polygon)) * 0.00005
    response = _polygon_current_response((polygon,), points, iron._PLAN)[:, :, 0]
    np.testing.assert_allclose(response, expected, rtol=2e-8, atol=1e-20)


@pytest.mark.parametrize("fill", [1.0, 0.2])
def test_linear_local_tangent_matches_differentiating_the_projected_law(fill):
    cells = iron._mesh(shapely.box(1, 0, 2, 1), 1.0)
    geometry = iron.linear_magnetisation_geometry(cells.polygons)
    owners = geometry["owners"]
    project = np.einsum(
        "qij,qj,q->qi",
        np.linalg.inv(geometry["gram"])[owners],
        geometry["basis"],
        geometry["weights"],
    )
    law = iron._fit_law([0, 0.2, 1.0], [2, 4, 2])
    operator = np.arange(36).reshape(6, 6) * 1e-10
    external = np.array([0.03, 0.01, 0.0, 0.06, 0.0, 0.02])
    operands = tuple(
        map(jnp.asarray, (operator, external, *law, geometry["basis"], project, owners))
    )
    if fill != 1:
        gain = (1 - fill) / fill * np.array([[0.6], [1.0]])
        operands += (jnp.array([fill]), jnp.asarray(gain))
    state = jnp.arange(6, dtype=jnp.float64) * 10
    jacobian = jax.jacfwd(iron._linear_residual)(state, operands)
    direction = iron.jla.lu_solve(iron._linear_factor(state, operands), jnp.ones(6))
    np.testing.assert_allclose(jacobian @ direction, np.ones(6), rtol=2e-14)


def test_finite_loop_reference_module_transmits_the_shell():
    """The shell measurement's reference module carries its own transmission.

    The shell script imports ``exterior_reference`` from this module, so a
    module that no longer defines it breaks every shell measurement while a
    suite that only stamps committed bytes stays green. The transmitted field
    is checked here against the closed-form shell shielding in ``controls``,
    an independent owner, and against the recorded finite-loop vector, rather
    than against a shorter truncation of the same series.
    """
    from scripts.iron_linear_magnetisation import reference
    from scripts.iron_linear_magnetisation.controls import (
        SHELL_PROBES,
        exact_shielding,
        loop,
    )

    assert callable(reference.exterior_reference)
    vacuum, shielded = reference.exterior_reference(10)
    owner = loop(SHELL_PROBES)
    np.testing.assert_allclose(vacuum, owner, rtol=2e-13, atol=1e-25)
    pure_vacuum, pure_shielded = reference.exterior_reference(1)
    np.testing.assert_allclose(
        pure_shielded * exact_shielding(), pure_vacuum, rtol=2e-15, atol=1e-25
    )
    shielding = np.linalg.norm(owner, axis=1) / np.linalg.norm(shielded, axis=1)
    np.testing.assert_allclose(
        shielding,
        [61.12438346603941, 61.0718066323272, 61.109581606774945],
        rtol=2e-12,
    )


def test_reference_stamp_refuses_wrong_revision_and_dirty_tree(tmp_path):
    import hashlib
    import subprocess
    from scripts.iron_linear_magnetisation.controls import require_clean_script

    script = tmp_path / "scripts" / "iron_linear_magnetisation" / "reference.py"
    script.parent.mkdir(parents=True)
    data = b'"""Reference measurement."""\n'
    script.write_bytes(data)

    def git(*arguments):
        return subprocess.check_output(
            ["git", "-C", str(tmp_path), *arguments], text=True
        ).strip()

    git("init", "--quiet")
    git("add", "scripts/iron_linear_magnetisation/reference.py")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "test: record reference\n\nProvide committed bytes for stamp checks.",
    )
    revision = git("rev-parse", "HEAD")
    blob = hashlib.sha1(
        b"blob %d\0" % len(data) + data, usedforsecurity=False
    ).hexdigest()
    assert require_clean_script(script, blob, revision) == blob
    with pytest.raises(SystemExit, match="executed revision differs"):
        require_clean_script(script, blob, "unresolvable-revision")
    with pytest.raises(SystemExit, match="executed script differs"):
        require_clean_script(script, "invalid-blob", revision)
    script.write_bytes(data + b"\n")
    with pytest.raises(SystemExit, match="dirty tree"):
        require_clean_script(script, blob, revision)


@pytest.mark.parametrize(
    "ratio, mu",
    [(0.5, 1000.0), (0.7, 100.0), (0.25, 10.0), (0.9, 1000.0)],
    ids=["half-radius", "seven-tenths", "quarter", "own-shell"],
)
def test_exact_shielding_follows_the_shell_it_is_given(ratio, mu):
    """The shared factor answers for the shell in its arguments, not its own.

    scripts/iron_linear_magnetisation/controls.py carries the repository's one
    closed-shell factor. It became the imas-efit control's owner when that case
    stopped restating the formula, so the parameters it took there are pinned
    here: the returned ratio must track both the radius ratio and mu, which a
    version that read its module constants could not do.
    """
    from scripts.iron_linear_magnetisation import controls

    expected = ((2 * mu + 1) * (mu + 2) - 2 * (mu - 1) ** 2 * ratio**3) / (9 * mu)
    factor = controls.exact_shielding(ratio, mu)
    assert factor == pytest.approx(expected, rel=1e-12), (ratio, mu)
    # The defaults are still this control's 0.9-1 m shell at mu_r = 1000, so a
    # bare call must equal the closed form at those two constants and not at the
    # parameters above.
    default_ratio = controls.SHELL_INNER_RADIUS / controls.SHELL_OUTER_RADIUS
    default_mu = controls.SHELL_MU
    expected_default = (
        (2 * default_mu + 1) * (default_mu + 2)
        - 2 * (default_mu - 1) ** 2 * default_ratio**3
    ) / (9 * default_mu)
    assert controls.exact_shielding() == pytest.approx(expected_default, rel=1e-15)
    if ratio != default_ratio or mu != default_mu:
        assert factor != pytest.approx(controls.exact_shielding(), rel=1e-6)


@pytest.mark.parametrize("batch_edges", [False, True], ids=["compact", "batch-edges"])
def test_linear_shell_operator_pin(monkeypatch, batch_edges):
    """The affine integration rule reproduces itself across tilings and its record.

    The 1e-12 comparison is in-process, and the stored record is checked at a
    bar loose enough to survive the CPU family that wrote it.
    """
    import json
    from pathlib import Path
    from scripts.iron_linear_magnetisation.controls import shell

    control = json.loads(
        (
            Path(__file__).parents[1]
            / "scripts"
            / "iron_linear_magnetisation"
            / "operator-control.json"
        ).read_text()
    )
    cells = iron._mesh(shell(), 0.04)
    assert len(cells.polygons) == control["shell_cells"] == 228
    import os

    full_reference = (
        os.environ.get("NOVA_LINEAR_OPERATOR_REFERENCE") if not batch_edges else None
    )
    polygons = (
        cells.polygons
        if full_reference
        else tuple(cells.polygons[index] for index in control["selected_cells"])
    )
    plan = iron._PLAN
    if batch_edges:
        from nova.biot import sectionaverage, tiledassembly

        section_nodes = sectionaverage.section_nodes
        assert sum(len(section_nodes(polygon, 6)[0]) for polygon in polygons) < 4096
        atoms = iron.linear_magnetisation_geometry(polygons)["atoms"]
        assert plan.tile_count(len(atoms), len(atoms)) == 1

        def split_weights(polygon, order):
            points, weights = section_nodes(polygon, order)
            if np.array_equal(polygon, polygons[0]):
                repeats = (4096 + len(points) - 1) // len(points)
                points = np.tile(points, (repeats, 1))
                weights = np.tile(weights / repeats, repeats)
            return points, weights

        # Splitting weights preserves the rule while crossing a real flush.
        assert len(split_weights(polygons[0], 6)[0]) >= 4096
        assert len(polygons) > 1
        crossing = tiledassembly.TilePlan(8, 8, plan.block, plan.n_panels, plan.n_nodes)
        assert any(s.stop <= t.start for t, s in crossing.tiles(len(atoms), len(atoms)))
        with monkeypatch.context() as patch:
            patch.setattr(sectionaverage, "section_nodes", split_weights)
            actual, _ = iron.linear_galerkin_cell_interaction(polygons, plan=crossing)
        # The same owner and CPU compare batching without cross-platform rounding.
        expected, _ = iron.linear_galerkin_cell_interaction(polygons, plan=plan)
    else:
        from nova.biot import tiledassembly

        actual, _ = iron.linear_galerkin_cell_interaction(polygons, plan=plan)
        if full_reference:
            expected = np.load(full_reference)
        else:
            # The comparison is in-process because a stored float dump is bound
            # to the CPU family that wrote it: the recorded assembly differs
            # from a Broadwell node's by about 8.5e-12, which no 1e-12 bar
            # survives.  The reference here is the same rule assembled through
            # a different tiling in this process, so the family cancels.
            single = tiledassembly.TilePlan(
                8, 8, plan.block, plan.n_panels, plan.n_nodes
            )
            expected, _ = iron.linear_galerkin_cell_interaction(polygons, plan=single)
    assert np.isfinite(actual).all()
    difference = actual - expected
    relative = np.linalg.norm(difference) / np.linalg.norm(expected)
    maximum = np.max(np.abs(difference)) / np.max(np.abs(expected))
    # The record is provenance: revision f5d4f1e0, its selected cells, and a
    # family-tolerant reading of the rule it was generated from.  A rule swap
    # moves the assembly by about 1.9e-7, four orders above this bar.
    recorded = np.array(control["operator"], dtype=float)
    provenance = float(np.linalg.norm(actual - recorded) / np.linalg.norm(recorded))
    print(
        "40 mm operator metrics",
        json.dumps(
            dict(
                unknowns=len(actual),
                frobenius_relative=float(relative),
                max_entry_relative=float(maximum),
                record_relative=provenance,
            )
        ),
    )
    assert relative <= 1e-12
    assert maximum <= 1e-12
    assert provenance <= 1e-9


def test_paired_polygon_tiles_reuse_one_shape_and_preserve_cartesian_rows():
    from nova.biot import tiledassembly as tiled

    triangle = np.array([[1.0, 0.0], [1.01, 0.0], [1.0, 0.01]])
    edge, weight, norm = tiled.pad_batch(
        [triangle, triangle + [0.1, 0.0], triangle + [0.0, 0.1]], edge_count=3
    )
    points = np.array([[0.8, 0.1], [2.0, 0.2], [1.001, 0.002]])
    for flux_only in (False, True):
        cartesian = tiled.tile_evaluator(
            tiled.TilePlan(3, 3, 9, 16, 48),
            batched=True,
            edge_count=3,
            flux_only=flux_only,
        )
        expected = np.array(cartesian(*points.T, edge, weight, norm))[
            :, np.arange(3), np.arange(3)
        ]
        paired = tiled.tile_evaluator(
            tiled.TilePlan(3, 3, 8, 16, 48),
            batched=True,
            edge_count=3,
            flux_only=flux_only,
            pairwise=True,
        )
        actual = np.array(paired(*points.T, edge, weight, norm))
        contributions = []
        for index in range(len(weight)):
            isolated = np.zeros_like(weight)
            isolated[index] = weight[index]
            contributions.append(
                np.array(cartesian(*points.T, edge, isolated, norm))[
                    :, np.arange(3), np.arange(3)
                ]
            )
        scale = np.abs(contributions).sum(axis=0)
        assert np.isfinite(actual).all()
        assert np.all(np.abs(actual - expected) <= 1e-12 * scale)
        print(
            "paired polygon error over absolute edge sum:",
            float(np.max(np.abs(actual - expected) / scale)),
        )
        paired(*points[:1].T, edge[:, :, :1], weight[:, :1], norm[:1])
        assert paired.compile_count == 1
        with pytest.raises(ValueError, match="one source per target"):
            paired(*points[:1].T, edge, weight, norm)


def test_polygon_current_routes_share_the_warm_tile_owner():
    from nova.biot import tiledassembly as tiled

    for kernel in ("quadrature", "closed"):
        evaluator = tiled._polygon_current_evaluator(True, 192, kernel)
        assert evaluator is tiled._polygon_current_evaluator(True, 192, kernel)
        assert evaluator.kernel == kernel
        assert evaluator.pairwise
        assert evaluator.components == ("Psi",)


@pytest.mark.parametrize("basis", ["constant", "linear"])
def test_persisted_interaction_reuses_operator_bit_identically(
    tmp_path, monkeypatch, basis
):
    region = shapely.box(1, 0, 1.2, 0.2)
    size = 0.2
    cells = iron._mesh(region, size)
    matrix = iron._galerkin_interaction(cells, basis=basis)
    path = tmp_path / "interaction.npy"
    stored = iron.save_magnetisation_interaction(
        path, matrix, region=region, cell_size=size, basis=basis
    )
    loaded = iron.load_magnetisation_interaction(
        path, region=region, cell_size=size, basis=basis
    )
    np.testing.assert_array_equal(loaded.matrix, matrix)
    assert loaded.geometry_digest == stored.geometry_digest

    def external(points):
        return np.column_stack((0.02 + points[:, 0] * 0.001, points[:, 1] * 0.01))

    arguments = dict(cell_size=size, basis=basis, tolerance=1e-12)
    expected = iron.solve_magnetisation(region, external, [0, 1], [2, 2], **arguments)

    def refuse(*args, **kwargs):
        pytest.fail("reassembly called despite a prebuilt interaction")

    monkeypatch.setattr(iron, "_galerkin_interaction", refuse)
    actual = iron.solve_magnetisation(
        region, external, [0, 1], [2, 2], interaction=loaded, **arguments
    )
    assert expected.converged and actual.converged
    np.testing.assert_array_equal(actual.magnetisation, expected.magnetisation)
    np.testing.assert_array_equal(actual.residual_history, expected.residual_history)
    points = np.array([[2.0, 0.3], [3.0, 0.0]])
    np.testing.assert_array_equal(actual.field(points), expected.field(points))
    half = iron.solve_magnetisation(
        region,
        lambda p: 0.5 * external(p),
        [0, 1],
        [2, 2],
        interaction=loaded,
        **arguments,
    )
    assert half.converged
    assert np.linalg.norm(half.magnetisation) < np.linalg.norm(actual.magnetisation)


@pytest.mark.parametrize("basis", ["constant", "linear"])
def test_persisted_interaction_refuses_different_mesh(tmp_path, basis):
    region = shapely.box(1, 0, 1.2, 0.2)
    size = 0.2
    cells = iron._mesh(region, size)
    width = len(cells.polygons) * (6 if basis == "linear" else 2)
    path = tmp_path / "interaction.npy"
    stored = iron.save_magnetisation_interaction(
        path, np.zeros((width, width)), region=region, cell_size=size, basis=basis
    )
    # Equal cell counts and matrix shapes cannot identify translated geometry.
    other = shapely.box(2, 0, 2.2, 0.2)
    with pytest.raises(ValueError, match="geometry digest"):
        iron.load_magnetisation_interaction(
            path, region=other, cell_size=size, basis=basis
        )
    with pytest.raises(ValueError, match="geometry digest"):
        iron.solve_magnetisation(
            other,
            lambda p: np.zeros_like(p),
            [0, 1],
            [2, 2],
            cell_size=size,
            basis=basis,
            interaction=stored,
        )


@pytest.mark.parametrize("fill", [1.0, 0.2])
def test_linear_fill_and_cross_field_match_affine_tensor(monkeypatch, fill):
    """Affine spatial variation retains the per-cell iron constitutive tensor."""
    region = shapely.box(1, 0, 2, 1)
    cells = iron._mesh(region, 1.0)
    geometry = iron.linear_magnetisation_geometry(cells.polygons)
    monkeypatch.setattr(
        iron, "_galerkin_interaction", lambda *args, **kwargs: np.zeros((6, 6))
    )

    def external(points):
        return np.column_stack((0.02 + 0.01 * points[:, 0], 0.03 + 0.04 * points[:, 1]))

    cross = np.array([[0.4, 0.0]])
    mu = 50.0
    beta = 1 - 1 / mu
    effective = fill * beta / iron._MU0 / (1 - beta * (1 - fill) * (1 - cross[0]))
    expected = np.linalg.solve(
        geometry["gram"][0],
        geometry["basis"].T
        @ (geometry["weights"][:, None] * external(geometry["points"]) * effective),
    )
    result = iron.solve_magnetisation(
        region,
        external,
        [0, 10],
        [mu, mu],
        cell_size=1.0,
        basis="linear",
        fill_fraction=fill,
        cross_field_factor=cross,
    )
    assert result.converged and result.iterations == 1
    np.testing.assert_allclose(
        result.linear_coefficients[:, 0].T,
        expected,
        rtol=1e-12,
        atol=1e-12 * np.max(np.abs(expected)),
    )
    np.testing.assert_allclose(
        result.iron_magnetisation[0], expected[0] / fill, rtol=1e-12
    )
    np.testing.assert_allclose(result.permeability_relative, mu, rtol=1e-12)
    if fill == 1:
        implicit = iron.solve_magnetisation(
            region, external, [0, 10], [mu, mu], cell_size=1.0, basis="linear"
        )
        for name in (
            "magnetisation",
            "linear_coefficients",
            "permeability_relative",
            "residual_history",
        ):
            np.testing.assert_array_equal(
                getattr(result, name), getattr(implicit, name)
            )


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_linear_volume_rule_holds_the_demagnetisation_bound(monkeypatch):
    """The near-field volume rule holds the bound where the delivered rule does not.

    The volume potential integrates a section quadrature of a logarithmic
    self-term. Six nodes per triangle, the delivered rule, leaves the assembled
    form non-dissipative on a 40 mm graded mesh. The shipped rule integrates
    twelve nodes against the pairs inside eight least widths of each other and
    six elsewhere. It must land inside the bound while the delivered six-node
    rule everywhere fails it, and it must stay within 1e-8 of the global
    twelve-node operator, the margin a measured 2.73e-9 leaves on this mesh.

    The 1e-8 is the lead's ruling of 2026-11-20, accepted as the match to the
    global twelve-node rule rather than as a coincidence. The mechanism sets
    its size: the shipped rule and the global one take the same twelve-node
    quadrature and differ only on the unflagged pairs, where the shipped rule
    keeps the delivered six-node section. An exact match therefore needs every
    pair flagged, which happens at 200 mm and 40 mm uniform shells, where the
    bound test is not the one that runs; on a graded 40/80 mm mesh 33 per cent
    of the pairs are flagged, the operator moves by the measured 2.73e-9, and
    1e-8 is the tolerance that admits it while still failing a mask that fires
    nowhere (the delivered operator, 7.2e-6 away by its bound) or everywhere
    (0.0, a different rule under review rather than a tolerance).
    """
    from nova.biot import tiledassembly

    region = iron.gate_shell()
    field = iron.graded_cell_size(
        [0.28, 0.4], [-0.4, 0.4], fine=0.04, coarse=0.08, cells_across=20
    )
    cells = iron._mesh(region, field)
    assert len(cells.polygons) > 40

    def assemble():
        return np.asarray(iron._galerkin_interaction(cells, basis="linear"))

    def bound(operator):
        return float(iron.galerkin_spectrum(cells, operator, basis="linear")["maximum"])

    def everywhere(flag):
        return lambda polygons: np.full(
            (len(polygons), len(polygons)), flag, dtype=bool
        )

    shipped = tiledassembly._volume_near_mask
    targeted = assemble()
    with monkeypatch.context() as patch:
        patch.setattr(tiledassembly, "_volume_near_mask", everywhere(True))
        twelve = assemble()
    difference = targeted - twelve
    relative = float(np.max(np.abs(difference)) / np.max(np.abs(twelve)))
    delivered_bound = None
    with monkeypatch.context() as patch:
        patch.setattr(tiledassembly, "_volume_near_mask", everywhere(False))
        delivered = assemble()
        delivered_bound = bound(delivered)
    assert tiledassembly._volume_near_mask is shipped
    print(
        "volume rule bound",
        json.dumps(
            dict(
                cells=len(cells.polygons),
                targeted=bound(targeted),
                delivered=delivered_bound,
                operator_relative=relative,
            )
        ),
    )
    assert bound(targeted) <= 1.0
    assert delivered_bound > 1.0
    # Lead ruling 2026-11-20: 1e-8 is the accepted operator match to the global
    # twelve-node rule. Both rules take the same twelve-node quadrature and
    # differ only on the unflagged pairs, where this one keeps the delivered
    # six-node section, so the distance equals the six-node rule's error on
    # those pairs and is zero only where every pair is flagged. Measured
    # 2.73e-9 here, three decades under the 7.2e-6 the delivered rule misses by
    # and three under the tolerance; a mask that fires nowhere lands at that
    # 7.2e-6 and fails, and one that fires everywhere leaves the operator equal
    # to the global rule rather than this one.
    assert relative <= 1e-8


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_frame_carries_the_bound_currents_exactly():
    """The passive frame carries the iron, not the air-core field.

    Three assertions, and each fails a distinct way of getting this wrong: a
    zero magnetisation must reproduce the air-core field bit for bit, so the
    frame cannot be passing the air-core columns through; the solved state's
    added field and flux must equal :meth:`BoundCurrents.field` and
    :meth:`BoundCurrents.psi` to round-off, so the frame and the material
    solve cannot drift apart; and the solved state must move the field, so a
    frame that silently contributes nothing fails.
    """
    from nova.frame.coilset import CoilSet
    from nova.frame.iron import insert_iron, set_iron_currents

    region = shapely.box(2.0, -0.1, 2.2, 0.1)
    table_b = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    table_mu = np.array([215.0, 1038.0, 1692.0, 175.0, 57.0])

    def external(points):
        points = np.asarray(points)
        return np.column_stack((5e-4 * np.ones(len(points)), -1e-4 * points[:, 0]))

    result = iron.solve_magnetisation(
        region,
        external,
        table_b,
        table_mu,
        cell_size=0.1,
        basis="linear",
        tolerance=1e-8,
        max_iterations=30,
    )
    bound = result.bound_currents()
    coilset = CoilSet(dcoil=0.05, tplasma="hex")
    coilset.coil.insert(3.5, 0.0, 0.2, 0.2, nturn=10.0, name="A", part="pf")
    targets = np.array([[2.1, 0.0], [2.5, 0.3], [3.0, 0.0], [1.5, -0.4]])
    coilset.sloc["A", "Ic"] = 1e5
    coilset.point.solve(targets)
    air = np.column_stack((np.asarray(coilset.point.br), np.asarray(coilset.point.bz)))
    air_psi = np.asarray(coilset.point.psi).copy()

    insert_iron(coilset, bound.zero())
    coilset.point.solve(targets)
    zero = np.column_stack((np.asarray(coilset.point.br), np.asarray(coilset.point.bz)))
    zero_psi = np.asarray(coilset.point.psi).copy()
    np.testing.assert_array_equal(zero, air)
    np.testing.assert_array_equal(zero_psi, air_psi)

    set_iron_currents(coilset, bound)
    coilset.point.solve(targets)
    with_iron = np.column_stack(
        (np.asarray(coilset.point.br), np.asarray(coilset.point.bz))
    )
    contribution = with_iron - air
    direct = bound.field(targets)
    assert np.max(np.abs(contribution - direct)) <= 1e-12 * np.max(np.abs(direct))
    direct_psi = bound.psi(targets)
    frame_psi = np.asarray(coilset.point.psi) - air_psi
    assert np.max(np.abs(frame_psi - direct_psi)) <= 1e-12 * np.max(np.abs(direct_psi))
    assert np.max(np.abs(contribution)) > 1e-6 * np.max(np.abs(air))


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_reloaded_coilset_accepts_the_iron_frame(tmp_path):
    """A CoilSet reloaded from its cache takes the frame with the same contract.

    A reloaded frame keeps attributes in its metaframe's ``additional`` table
    without carrying their defaults, and the rows the insert appends are filled
    from that table, so the insert raised ``KeyError`` on a stored CoilSet while
    passing on one built in process. The zero control must still be bitwise and
    the solved frame must still equal :meth:`BoundCurrents.field`.
    """
    from nova.frame.coilset import CoilSet
    from nova.frame.iron import insert_iron, set_iron_currents

    region = shapely.box(2.0, -0.1, 2.2, 0.1)
    table_b = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    table_mu = np.array([215.0, 1038.0, 1692.0, 175.0, 57.0])

    def external(points):
        points = np.asarray(points)
        return np.column_stack((5e-4 * np.ones(len(points)), -1e-4 * points[:, 0]))

    result = iron.solve_magnetisation(
        region,
        external,
        table_b,
        table_mu,
        cell_size=0.1,
        basis="linear",
        tolerance=1e-8,
        max_iterations=30,
    )
    bound = result.bound_currents()
    coilset = CoilSet(dcoil=0.05, tplasma="hex", filename="probe", dirname=tmp_path)
    coilset.coil.insert(3.5, 0.0, 0.2, 0.2, nturn=10.0, name="A", part="pf")
    coilset.firstwall.insert(
        [[2.4, 2.4, 3.4, 3.4, 2.4], [-1.0, 1.0, 1.0, -1.0, -1.0]], turn="hex"
    )
    targets = np.array([[2.1, 0.0], [3.0, 0.3]])
    coilset.sloc["A", "Ic"] = 1e5
    coilset.point.solve(targets)
    coilset.store()

    reloaded = CoilSet(filename="probe", dirname=tmp_path).load()
    reloaded.sloc["A", "Ic"] = 1e5
    reloaded.point.solve(targets)
    air = np.column_stack(
        (np.asarray(reloaded.point.br), np.asarray(reloaded.point.bz))
    )

    insert_iron(reloaded, bound.zero())
    reloaded.point.solve(targets)
    zero = np.column_stack(
        (np.asarray(reloaded.point.br), np.asarray(reloaded.point.bz))
    )
    np.testing.assert_array_equal(zero, air)

    set_iron_currents(reloaded, bound)
    reloaded.point.solve(targets)
    with_iron = np.column_stack(
        (np.asarray(reloaded.point.br), np.asarray(reloaded.point.bz))
    )
    direct = bound.field(targets)
    contribution = with_iron - air
    assert np.max(np.abs(contribution - direct)) <= 1e-12 * np.max(np.abs(direct))
    assert np.max(np.abs(contribution)) > 1e-6 * np.max(np.abs(air))


@pytest.mark.parametrize("fill", [1.0, 0.2])
@pytest.mark.parametrize("damping", [0.0, 0.01])
def test_split_linear_factor_preserves_differential_system(fill, damping):
    cells = iron._mesh(shapely.box(1, 0, 2, 1), 0.5)
    geometry = iron.linear_magnetisation_geometry(cells.polygons)
    owners = geometry["owners"]
    project = np.einsum(
        "qij,qj,q->qi",
        np.linalg.inv(geometry["gram"])[owners],
        geometry["basis"],
        geometry["weights"],
    )
    count = 6 * len(cells.polygons)
    rng = np.random.default_rng(123)
    operator = rng.normal(size=(count, count)) * 1e-10
    external = rng.normal(size=count) * 0.05
    operands = tuple(
        map(
            jnp.asarray,
            (
                operator,
                external,
                *iron._fit_law([0, 0.2, 1], [2, 4, 2]),
                geometry["basis"],
                project,
                owners,
            ),
        )
    )
    if fill != 1:
        operands += (
            jnp.full(len(cells.polygons), fill),
            jnp.full((2, len(cells.polygons)), (1 - fill) / fill),
        )
    state = jnp.arange(count, dtype=jnp.float64) * 10
    expected = iron._linear_factor(state, operands, jnp.asarray(damping))
    actual = iron._linear_split_factor(state, operands, jnp.asarray(damping))
    rhs = jnp.asarray(rng.normal(size=count))
    np.testing.assert_allclose(
        iron.jla.lu_solve(actual, rhs),
        iron.jla.lu_solve(expected, rhs),
        rtol=1e-12,
        atol=1e-14,
    )
    differential = jax.jacfwd(iron._linear_residual)(state, operands)
    differential += damping * jnp.eye(count)
    np.testing.assert_allclose(
        differential @ iron.jla.lu_solve(actual, rhs), rhs, rtol=1e-12, atol=1e-14
    )
    np.testing.assert_array_equal(operands[0], operator)


def test_split_linear_solve_preserves_nonlinear_probe_fields(monkeypatch):
    region = shapely.box(1, 0, 2, 1)
    cells = iron._mesh(region, 0.5)
    matrix = np.eye(6 * len(cells.polygons)) * iron._MU0 * 0.3
    interaction = iron.MagnetisationInteraction(
        matrix, iron._geometry_digest(cells, "linear"), "linear"
    )
    monkeypatch.setattr(
        iron, "_galerkin_interaction", lambda *a, **k: pytest.fail("assembly")
    )

    def external(points):
        return np.column_stack((0.02 * points[:, 0], 0.03 + 0.01 * points[:, 1]))

    results = [
        iron.solve_magnetisation(
            region,
            external,
            [0, 0.2, 1],
            [2, 4, 2],
            cell_size=0.5,
            basis="linear",
            interaction=interaction,
            linear_factorisation=route,
            tolerance=1e-10,
        )
        for route in ("combined", "split")
    ]
    assert all(result.converged for result in results)
    assert results[0].iterations >= 2
    probes = np.array([[3.0, 0.0], [4.0, 1.0], [6.0, 0.0]])
    np.testing.assert_allclose(
        results[1].field(probes), results[0].field(probes), rtol=1e-12, atol=1e-20
    )
    np.testing.assert_array_equal(interaction.matrix, matrix)


def test_linear_factorisation_refuses_unknown_route_and_constant_basis():
    for arguments in (
        {"linear_factorisation": "other"},
        {"linear_factorisation": "split"},
    ):
        with pytest.raises(ValueError, match="factorisation"):
            iron.solve_magnetisation(
                shapely.box(1, 0, 2, 1),
                lambda points: np.zeros_like(points),
                [0, 1],
                [10, 10],
                cell_size=1,
                **arguments,
            )


def test_west_route_comparison_detects_perturbed_interaction():
    from scripts.west_iron_linear.measure import interaction_agreement, probe_agreement

    reference = np.diag([1.0, 2.0, 3.0])
    assert interaction_agreement(reference, reference.copy())["entries"] == 9
    altered = reference.copy()
    altered[1, 0] = 1e-4
    with pytest.raises(AssertionError):
        interaction_agreement(reference, altered)
    probes = np.arange(1, 7, dtype=float).reshape(3, 2)
    assert probe_agreement(probes, probes.copy()) == [0.0, 0.0, 0.0]
    with pytest.raises(AssertionError):
        probe_agreement(probes, probes * 1.00001)


@pytest.mark.parametrize(
    "change, status",
    [
        (0.0099, "complete"),
        (0.01, "blocked"),
        (0.0101, "blocked"),
        (-0.0101, "blocked"),
    ],
)
def test_west_refinement_blocks_at_one_percent(change, status):
    from scripts.west_iron_linear.measure import refinement_verdict

    reference = np.ones(3)
    candidate = reference.copy()
    candidate[2] += change
    assert refinement_verdict(reference, candidate)["status"] == status


@pytest.mark.parametrize("fill", [1.0, 0.2])
@pytest.mark.parametrize("damping", [0.0, 0.01])
def test_metric_cholesky_step_matches_original_differential(fill, damping):
    from scipy.linalg import block_diag

    cells = iron._mesh(shapely.box(1, 0, 2, 1), 0.5)
    geometry = iron.linear_magnetisation_geometry(cells.polygons)
    owners = geometry["owners"]
    project = np.einsum(
        "qij,qj,q->qi",
        np.linalg.inv(geometry["gram"])[owners],
        geometry["basis"],
        geometry["weights"],
    )
    metric = np.zeros((len(cells.polygons), 6, 6))
    metric[:, :3, :3] = metric[:, 3:, 3:] = geometry["gram"]
    full_metric = block_diag(*geometry["gram"], *geometry["gram"])
    values, vectors = np.linalg.eigh(full_metric)
    half = (vectors * np.sqrt(values)) @ vectors.T
    inverse_half = (vectors / np.sqrt(values)) @ vectors.T
    rng = np.random.default_rng(426)
    symmetric = rng.normal(size=full_metric.shape)
    symmetric = symmetric @ symmetric.T
    symmetric *= 0.3 * iron._MU0 / np.linalg.norm(symmetric, 2)
    gram = inverse_half @ symmetric @ half
    operands = tuple(
        map(
            jnp.asarray,
            (
                gram,
                rng.normal(size=len(gram)) * 0.05,
                *iron._fit_law([0, 0.2, 1], [2, 4, 2]),
                geometry["basis"],
                project,
                owners,
            ),
        )
    )
    if fill != 1:
        operands += (
            jnp.full(len(metric), fill),
            jnp.full((2, len(metric)), (1 - fill) / fill * 0.5),
        )
    state = jnp.arange(len(gram), dtype=jnp.float64) * 10
    factor = iron._linear_cholesky_factor(
        state, operands, jnp.asarray(metric), jnp.asarray(damping)
    )
    update = iron._linear_cholesky_programs(state.device)[3]
    actual, _ = update(state, operands, factor, jnp.asarray(1.0))
    expected, _ = iron._linear_update(
        state,
        operands,
        iron._linear_factor(state, operands, jnp.asarray(damping)),
        jnp.asarray(1.0),
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    jacobian = jax.jacfwd(iron._linear_residual)(state, operands)
    differential = jacobian + damping * jnp.eye(len(gram))
    error = differential @ (actual - state) + iron._linear_residual(state, operands)
    assert (
        np.linalg.norm(error) / np.linalg.norm(iron._linear_residual(state, operands))
        < 1e-12
    )
    np.testing.assert_array_equal(operands[0], gram)


def test_metric_cholesky_rows_cover_components_and_partial_tile():
    rng = np.random.default_rng(47)
    count = 67
    dimension = 6 * count
    gram = rng.normal(size=(dimension, dimension))
    root = rng.normal(size=(count, 6, 6))
    transform = rng.normal(size=(count, 6, 6))
    gain = rng.uniform(size=(2, count))
    full_root = np.zeros((dimension, dimension))
    full_transform = np.zeros_like(full_root)
    for cell in range(count):
        index = np.r_[3 * cell + np.arange(3), 3 * (count + cell) + np.arange(3)]
        full_root[np.ix_(index, index)] = root[cell]
        full_transform[np.ix_(index, index)] = transform[cell]
    expected = (
        1.01 * np.eye(dimension)
        - full_root @ (gram + np.diag(np.repeat(gain.reshape(-1), 3))) @ full_transform
    )
    column, write, _, _ = iron._linear_cholesky_programs(jax.devices()[0])
    buffer = jax.jit(lambda: jnp.zeros((dimension, dimension)), out_shardings=column)()
    for first in range(0, count, 64):
        buffer = write(
            buffer,
            jnp.asarray(gram),
            jnp.asarray(root),
            jnp.asarray(transform),
            jnp.asarray(gain),
            jnp.asarray(1.01),
            jnp.asarray(first),
            min(64, count - first),
        )
    np.testing.assert_allclose(buffer, expected, rtol=1e-12, atol=1e-12)


def test_metric_cholesky_nonlinear_solution_and_probe_agreement(monkeypatch):
    region = shapely.box(1, 0, 2, 1)
    cells = iron._mesh(region, 0.5)
    matrix = np.eye(6 * len(cells.polygons)) * iron._MU0 * 0.3
    interaction = iron.MagnetisationInteraction(
        matrix, iron._geometry_digest(cells, "linear"), "linear"
    )

    def external(points):
        return np.column_stack((0.02 * points[:, 0], 0.03 + 0.01 * points[:, 1]))

    results = [
        iron.solve_magnetisation(
            region,
            external,
            [0, 0.2, 1],
            [2, 4, 2],
            cell_size=0.5,
            basis="linear",
            interaction=interaction,
            linear_factorisation=route,
            tolerance=1e-12,
        )
        for route in ("combined", "cholesky")
    ]
    assert all(result.converged for result in results)
    assert results[0].iterations >= 2
    expected, actual = (result.linear_coefficients for result in results)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-12
    probes = np.array([[3.0, 0.0], [4.0, 1.0], [6.0, 0.0]])
    expected, actual = (result.field(probes) for result in results)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-12


@pytest.mark.parametrize("scale, indefinite", [(0.3, False), (1.6, True)])
def test_metric_cholesky_refuses_a_matrix_with_a_negative_eigenvalue(scale, indefinite):
    """The in-place Cholesky route refuses an indefinite Newton matrix.

    The symmetric system is B = I - R G W, with the spectrum of the
    metric-weighted interaction G in [0, mu0] and the material differential
    bounded by mu0, so B is positive definite. The unrepaired graded operator
    broke that bound: its quotient was 1.0259, B carried one negative
    eigenvalue, and no Cholesky factor exists. A failed factorisation must
    raise rather than return a buffer left holding non-finite entries. The
    same operands at a bounded quotient must still factor, so the refusal is
    the indefiniteness and not the route.
    """
    from scipy.linalg import block_diag

    cells = iron._mesh(shapely.box(1, 0, 2, 1), 0.5)
    geometry = iron.linear_magnetisation_geometry(cells.polygons)
    owners = geometry["owners"]
    project = np.einsum(
        "qij,qj,q->qi",
        np.linalg.inv(geometry["gram"])[owners],
        geometry["basis"],
        geometry["weights"],
    )
    metric = np.zeros((len(cells.polygons), 6, 6))
    metric[:, :3, :3] = metric[:, 3:, 3:] = geometry["gram"]
    full_metric = block_diag(*geometry["gram"], *geometry["gram"])
    values, vectors = np.linalg.eigh(full_metric)
    half = (vectors * np.sqrt(values)) @ vectors.T
    inverse_half = (vectors / np.sqrt(values)) @ vectors.T
    rng = np.random.default_rng(426)
    symmetric = rng.normal(size=full_metric.shape)
    symmetric = symmetric @ symmetric.T
    interaction = symmetric * scale * iron._MU0 / np.linalg.norm(symmetric, 2)
    gram = inverse_half @ interaction @ half
    operands = tuple(
        map(
            jnp.asarray,
            (
                gram,
                rng.normal(size=len(gram)) * 0.05,
                *iron._fit_law([0, 0.2, 1], [2, 4, 2]),
                geometry["basis"],
                project,
                owners,
            ),
        )
    )
    state = jnp.arange(len(gram), dtype=jnp.float64) * 10
    local, root, transform, eigenvalues = iron._linear_cholesky_local(
        state, operands, jnp.asarray(metric)
    )
    count = len(cells.polygons)
    dimension = 6 * count
    full_root = np.zeros((dimension, dimension))
    full_transform = np.zeros_like(full_root)
    for cell in range(count):
        index = np.r_[3 * cell + np.arange(3), 3 * (count + cell) + np.arange(3)]
        full_root[np.ix_(index, index)] = np.asarray(root)[cell]
        full_transform[np.ix_(index, index)] = np.asarray(transform)[cell]
    system = np.eye(dimension) - full_root @ np.asarray(gram) @ full_transform
    system = (system + system.T) / 2
    spectrum = np.linalg.eigh(system)[0]
    assert np.asarray(eigenvalues).min() > 0
    assert int(np.sum(spectrum < 0)) == (1 if indefinite else 0)
    if indefinite:
        with pytest.raises(ValueError, match="not positive definite"):
            iron._linear_cholesky_factor(
                state, operands, jnp.asarray(metric), jnp.asarray(0.0)
            )
    else:
        triangle, *_ = iron._linear_cholesky_factor(
            state, operands, jnp.asarray(metric), jnp.asarray(0.0)
        )
        assert np.isfinite(np.asarray(triangle)).all()


def _synthetic_control_receipt(
    tmp_path, *, device="H200", revision=None, errors=None, solid_rms=1.5, cross=0.4
):
    """Write a section-derived control receipt whose arms satisfy the gate."""
    from scripts.iron_limb_production.gate import _CONTROL_REVISION

    limit_errors = {"plain": 0.50, "smear": 0.60, "geometry": 0.05, "fitted": 0.055}
    limit_errors.update(errors or {})
    control = [
        dict(
            model=model,
            mu=mu,
            size_m=0.032,
            converged=True,
            device=device,
            vessel_relative_rms=limit_errors[model],
            cross_field_factor=cross if model == "geometry" else None,
            iron_T=[[0.01, 0.02]] * 16,
        )
        for model in ("plain", "smear", "geometry", "fitted")
        for mu in (50.0, 200.0)
    ]
    control += [
        dict(
            model="solid",
            mu=mu,
            size_m=0.064,
            converged=True,
            device=device,
            vessel_relative_rms=solid_rms,
            cross_field_factor=None,
            iron_T=[[0.01, 0.02]] * 16,
        )
        for mu in (50.0, 200.0)
    ]
    receipt = dict(
        revision=_CONTROL_REVISION if revision is None else revision,
        device=device,
        geometry_factor=0.4,
        control=control,
    )
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(receipt))
    return path


def test_synthetic_control_receipt_validates_the_section_geometry(tmp_path):
    """The gate accepts a self-consistent section receipt and reports its bounds."""
    from scripts.iron_limb_production.gate import validate_control_receipt

    path = _synthetic_control_receipt(tmp_path)
    result = validate_control_receipt(path)
    assert result["passed"] is True
    assert result["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [(row["mu"], row["limit"]) for row in result["acceptance"]] == [
        (50.0, 0.10),
        (200.0, 0.11),
    ]
    assert all(row["passed"] for row in result["acceptance"])
    assert len(result["comparison"]) == 8
    assert {row["mu"] for row in result["solid"]} == {50.0, 200.0}


def test_synthetic_control_receipt_refuses_a_foreign_revision(tmp_path):
    """A receipt measured at another revision is not the gate's acceptance."""
    from scripts.iron_limb_production.gate import validate_control_receipt

    path = _synthetic_control_receipt(tmp_path, revision="0" * 40)
    with pytest.raises(AssertionError, match="the gate expects"):
        validate_control_receipt(path)


def test_synthetic_control_receipt_refuses_a_fine_grid_off_the_h200(tmp_path):
    """Fine-grid acceptance is device-qualified: another card cannot carry it."""
    from scripts.iron_limb_production.gate import validate_control_receipt

    path = _synthetic_control_receipt(tmp_path, device="P100")
    with pytest.raises(AssertionError, match="H200"):
        validate_control_receipt(path)


def test_synthetic_control_receipt_refuses_a_solid_arm_like_the_filled_solve(
    tmp_path,
):
    """The solid-outline arm must exceed 100 % of the reference to prove contrast."""
    from scripts.iron_limb_production.gate import validate_control_receipt

    path = _synthetic_control_receipt(tmp_path, solid_rms=0.5)
    with pytest.raises(AssertionError, match="must exceed 100 %"):
        validate_control_receipt(path)


def test_synthetic_control_receipt_refuses_a_geometry_arm_beyond_its_bound(tmp_path):
    """Each permeability carries its own vessel-relative bound."""
    from scripts.iron_limb_production.gate import validate_control_receipt

    path = _synthetic_control_receipt(tmp_path, errors={"geometry": 0.2})
    with pytest.raises(AssertionError, match="exceeds bound"):
        validate_control_receipt(path)


def test_synthetic_control_receipt_refuses_a_smear_ratio_above_one_third(tmp_path):
    """The section arm must reduce the vessel-relative error by two thirds."""
    from scripts.iron_limb_production.gate import validate_control_receipt

    path = _synthetic_control_receipt(tmp_path, errors={"geometry": 0.05, "smear": 0.1})
    with pytest.raises(AssertionError, match="smear ratio"):
        validate_control_receipt(path)


def test_synthetic_control_receipt_refuses_a_cross_field_factor_off_the_section(
    tmp_path,
):
    """The section's 0.4 cross-field factor is part of the acceptance, not a label."""
    from scripts.iron_limb_production.gate import validate_control_receipt

    path = _synthetic_control_receipt(tmp_path, cross=0.5)
    with pytest.raises(AssertionError):
        validate_control_receipt(path)


def _route_pair(scale=1.0):
    """A reference route and a candidate that is exactly ``scale`` times it."""
    rng = np.random.default_rng(20261205)
    reference = dict(coefficients=rng.normal(size=(2, 5, 3)))
    reference["fields"] = rng.normal(size=(3, 2)) + 10.0
    candidate = {key: value * scale for key, value in reference.items()}
    return reference, candidate


def test_route_agreement_accepts_an_identical_route():
    """A route compared with itself sits at zero and passes both bars."""
    from scripts.west_iron_linear.agreement import verdict

    reference, candidate = _route_pair(scale=1.0)
    record = verdict(reference, candidate)
    assert record["coefficient_worst"] == 0.0
    assert max(record["probe_relative"]) == 0.0
    assert record["coefficient_pass"]
    assert record["probe_pass"]


def test_route_agreement_refuses_a_route_perturbed_by_one_e_minus_ten():
    """A 1e-10 perturbation is above both ruling bars and must be refused.

    The coefficient bar is 1e-11 and the probe bar 1e-12, so a route scaled by
    ``1 + 1e-10`` is a factor ten over the coefficient bar and a hundred over
    the probe bar. If either comparison is loosened to accept it, the route
    that fits the card could change a value without the check refusing it.
    """
    from scripts.west_iron_linear.agreement import verdict

    reference, candidate = _route_pair(scale=1.0 + 1e-10)
    record = verdict(reference, candidate)
    assert record["coefficient_worst"] == pytest.approx(1e-10, rel=1e-6)
    assert not record["coefficient_pass"]
    assert not record["probe_pass"]


def _flat_capacity_entry(live_bytes, retained_bytes=0):
    """One measured program set with an optional resident interaction term."""
    return dict(
        compiled_live_bytes=live_bytes,
        programs={
            "row_construction": dict(live_bytes=live_bytes),
            "factor": dict(retained_interaction_bytes=retained_bytes),
        },
    )


def test_factor_capacity_refuses_a_factorisation_it_does_not_own():
    """The Cholesky route's programs belong to the row-construction owner.

    A bare factor measured under the same name reports a different basis, so
    asking this function for it must fail rather than return a smaller number.
    """
    from scripts.west_iron_linear.measure import factor_capacity

    with pytest.raises(ValueError, match="does not own"):
        factor_capacity(None, None, None, factorisation="cholesky")


def test_capacity_projection_is_quadratic_and_keeps_the_interaction():
    """Every route's projected peak is its measured live bytes times the ratio."""
    from scripts.west_iron_linear.route_fit import EIGHT_FORTY_UNKNOWNS, capacity_record

    unknowns = 35184
    ratio = (EIGHT_FORTY_UNKNOWNS / unknowns) ** 2
    agreement = dict(coefficient_pass=True, probe_pass=True)
    interaction = 8 * unknowns**2
    for route, retained in (
        ("combined", 0),
        ("split", interaction),
        ("cholesky", interaction),
    ):
        entry = _flat_capacity_entry(10_000_000_000, retained)
        record = capacity_record(entry, unknowns, agreement, route)
        assert record["projected"]["ratio"] == pytest.approx(ratio)
        assert record["projected"]["live_bytes"] == pytest.approx(
            entry["compiled_live_bytes"] * ratio
        )
        assert record["projected"]["fits"] is (
            record["projected"]["live_bytes"] < record["projected"]["card_bytes"]
        )
        assert record["projected"]["shortfall_bytes"] == pytest.approx(
            record["projected"]["live_bytes"] - record["projected"]["card_bytes"]
        )
        assert record["projected"]["satisfies_coefficient_bar"] is True
        assert record["projected"]["satisfies_probe_bar"] is True
        assert record["interaction_bytes"] == interaction
        assert record["interaction_resident"] is True
        assert record["interaction_accounting"] == (
            "argument" if route == "combined" else "retained"
        )
        assert record["retained_interaction_bytes"] == retained


def test_spectrum_recovers_a_planted_eigenvalue_and_its_residual():
    """The Lanczos estimate agrees with a dense decomposition and reports a residual.

    The route decision rests on this number, so the estimate is checked against
    the dense answer on a matrix whose smallest eigenvalue is known, and the
    residual it reports is verified directly, not taken on trust.
    """
    from scripts.west_iron_linear.route_fit import matrix_scale, spectrum

    rng = np.random.default_rng(20261205)
    basis = np.linalg.qr(rng.normal(size=(40, 40)))[0]
    eigenvalues = np.linspace(0.003, 2.0, 40)
    matrix = (basis * eigenvalues) @ basis.T
    matrix = (matrix + matrix.T) / 2
    record = spectrum(jnp.asarray(matrix), steps=60, cross_check=True)
    dense = float(np.linalg.eigvalsh(matrix)[0])
    assert record["smallest_eigenvalue"] == pytest.approx(dense, rel=1e-6)
    assert record["residual"] < 1e-9 * max(record["scale"], 1.0)
    _, vectors = np.linalg.eigh(matrix)
    residual = float(np.linalg.norm(matrix @ vectors[:, 0] - dense * vectors[:, 0]))
    assert residual <= 1e-12 * max(record["scale"], 1.0)
    assert record["cross_check"]["eigenvalue"] == pytest.approx(dense, rel=1e-9)
    assert record["cross_check"]["difference"] < 1e-8
    assert matrix_scale(jnp.asarray(matrix)) == pytest.approx(2.0, rel=0.05)


def test_symmetric_newton_matrix_is_symmetric_and_definite_at_zero():
    """The guard's matrix is symmetric and its smallest eigenvalue is positive.

    The assembly feeds the guard and the spectrum report, so its symmetry and
    the definiteness the guard asserts are checked on a one-cell problem whose
    operands are built the way the production solve builds them.
    """
    from scripts.west_iron_linear.route_fit import spectrum, symmetric_newton_matrix

    cells = iron._mesh(shapely.box(1.0, 0.0, 2.0, 1.0), 1.0)
    interaction = iron._galerkin_interaction(cells, basis="linear")
    geometry = iron.linear_magnetisation_geometry(cells.polygons)

    def external(points):
        return np.column_stack((0.02 + 0.01 * points[:, 0], 0.03 + 0.04 * points[:, 1]))

    owners = geometry["owners"]
    values = np.asarray(external(geometry["points"]), dtype=np.float64)
    project = np.einsum(
        "qij,qj,q->qi",
        np.linalg.inv(geometry["gram"])[owners],
        geometry["basis"],
        geometry["weights"],
    )
    projected = np.zeros((2, len(cells.polygons), 3))
    for component in range(2):
        np.add.at(projected[component], owners, project * values[:, component, None])
    knots, coefficients, ends = iron._fit_law([0.0, 0.2, 1.0], [2.0, 4.0, 2.0])
    operands = (
        iron._stage_linear_interaction(interaction),
        jnp.asarray(projected.reshape(-1)),
        *(
            jnp.asarray(value, dtype=jnp.float64)
            for value in (knots, coefficients, ends)
        ),
        jnp.asarray(geometry["basis"]),
        jnp.asarray(project),
        jnp.asarray(owners),
    )
    metric = np.zeros((len(cells.polygons), 6, 6))
    metric[:, :3, :3] = geometry["gram"]
    metric[:, 3:, 3:] = geometry["gram"]
    state = jnp.zeros(6 * len(cells.polygons))
    matrix, _ = symmetric_newton_matrix(state, operands, jnp.asarray(metric))
    jax.block_until_ready(matrix)
    scale = float(jnp.linalg.norm(matrix))
    assert float(jnp.linalg.norm(matrix - matrix.mT)) <= 1e-12 * scale
    record = spectrum(matrix, steps=20, cross_check=True)
    assert record["smallest_eigenvalue"] > 0
    assert record["smallest_eigenvalue"] == pytest.approx(
        record["cross_check"]["eigenvalue"], rel=1e-6
    )


def _route_figure_receipt():
    """A route-fit receipt shaped like the committed one.

    The values are the measured ones, and the Cholesky route's measured
    storage is deliberately the lowest mark, so a pinned axis floor below it
    clips that mark.
    """
    return {
        "route_agreement": {
            "split": {
                "coefficient_worst": 3.589e-12,
                "probe_relative": [4.228e-14, 4.249e-14, 1.820e-14],
            },
            "cholesky": {
                "coefficient_worst": 3.094e-12,
                "probe_relative": [5.492e-14, 2.767e-14, 6.261e-14],
            },
        },
        "bars": {"coefficient": 1e-11, "probe": 1e-12},
        "capacity": {
            "combined": {
                "compiled_live_gb": 39.64,
                "projected": {"live_gb": 158.01, "card_gb": 150.755},
            },
            "split": {
                "compiled_live_gb": 29.74,
                "projected": {"live_gb": 118.54, "card_gb": 150.755},
            },
            "cholesky": {
                "compiled_live_gb": 20.03,
                "projected": {"live_gb": 79.83, "card_gb": 150.755},
            },
        },
    }


def test_route_figure_draws_every_mark_inside_its_axes():
    """Every mark a panel draws lies inside the limits the panel sets.

    The shared save check inspects text artists only, so a marker outside the
    axes vanishes from the figure without any refusal. A fixed lower limit on
    the card panel would clip the Cholesky route's measured storage, which is
    the lowest mark, and this assertion is what makes that regression fail.
    """
    from matplotlib import pyplot as plt

    from scripts.west_iron_linear import route_figure

    receipt = _route_figure_receipt()
    route_figure.style()
    figure, (agreement, memory) = route_figure.draw(receipt)
    try:
        for axis in (agreement, memory):
            bottom, top = axis.get_ylim()
            drawn = [
                float(line.get_ydata()[0])
                for line in axis.lines
                if line.get_marker() not in (None, "", "None")
            ]
            assert drawn, "the panel drew no marks"
            assert min(drawn) >= bottom
            assert max(drawn) <= top
        bottom, top = memory.get_ylim()
        for entry in receipt["capacity"].values():
            assert bottom <= float(entry["compiled_live_gb"]) <= top
            assert bottom <= float(entry["projected"]["live_gb"]) <= top
        lowest = min(
            float(entry["compiled_live_gb"]) for entry in receipt["capacity"].values()
        )
        assert lowest >= bottom
    finally:
        plt.close(figure)


def test_route_figure_names_each_marker_category_once():
    """Each panel names its marker categories once, in its legend.

    A direct label beside the first route repeated the agreement legend's two
    entries, spending ink twice on the same information and colliding with the
    legend if a third route is added.
    """
    from matplotlib import pyplot as plt

    from scripts.west_iron_linear import route_figure

    route_figure.style()
    figure, (agreement, memory) = route_figure.draw(_route_figure_receipt())
    try:
        direct = [text.get_text() for text in agreement.texts]
        assert "coefficient" not in direct
        assert "probe field" not in direct
        assert [text.get_text() for text in agreement.get_legend().get_texts()] == [
            "coefficient",
            "probe field",
        ]
        assert [text.get_text() for text in memory.get_legend().get_texts()] == [
            "measured 16/80",
            "projected 8/40",
            "past the 151 GB card",
        ]
    finally:
        plt.close(figure)
