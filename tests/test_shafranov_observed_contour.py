"""The constraint reads the diagnostic contour functional on the Biot image."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nova.equilibrium.constraint import ConstraintContext, ExternalShafranovConstraint
from nova.equilibrium.conservation import FluxLattice
from nova.equilibrium.diagnostics import (
    beta_p_plus_half_internal_inductance,
    shafranov_contour_integrals,
)
from nova.equilibrium.forward import ForwardProfile
from nova.equilibrium.forward_operator import (
    ForwardFluxOperator,
    PrescribedCurrentField,
)
from nova.equilibrium.observation import ClippedIntegralMeasure
from nova.equilibrium.stencil_mesh import StencilMesh
from nova.geometry.hexstencil import hex_stencil
from nova.jax.config import configure_dtypes
from tests.test_equilibrium_diagnostics import (
    _analytic_row,
    cerfon_freidberg_single_null,
)

configure_dtypes()
assert jax.config.jax_enable_x64 is True

CERTIFICATE = Path(__file__).resolve().parents[1] / (
    "docs/figures/constraint-augmented-newton-krylov/shafranov-integral/receipt.json"
)


def _profile(resolution=161):
    """Image the certificate's analytic field through the production reader."""
    case = cerfon_freidberg_single_null()
    row = _analytic_row(case, sampling=501, resolution=401)
    contour = np.asarray(case.separatrix(2001), dtype=np.float64)
    lower, upper = row.contour.min(axis=0), row.contour.max(axis=0)
    margin = 0.05 * (upper - lower)
    lattice = FluxLattice(
        np.linspace(lower[0] - margin[0], upper[0] + margin[0], resolution),
        np.linspace(lower[1] - margin[1], upper[1] + margin[1], resolution),
    )
    coordinate = np.asarray(lattice.coordinate)
    gradient = case.gradient(coordinate)
    response = PrescribedCurrentField(
        response=jnp.zeros((lattice.node_count, 1)),
        current=jnp.ones(1),
        radial_response=jnp.asarray((-gradient[:, 1] / coordinate[:, 0])[:, None]),
        vertical_response=jnp.asarray((gradient[:, 0] / coordinate[:, 0])[:, None]),
    )
    mesh = StencilMesh(coordinate, hex_stencil(lattice.shape), lattice.cell_area)
    source = SimpleNamespace(
        boundary_field_function=1.0,
        core=SimpleNamespace(
            field_function_squared=lambda *args: jnp.full(
                lattice.node_count,
                row.toroidal_field_integral * row.major_radius**2 / row.volume,
            )
        ),
    )
    operator = SimpleNamespace(
        source=source,
        moment_geometry=object(),
        grid=SimpleNamespace(
            node_number=lattice.node_count,
            coordinate=coordinate,
            null=SimpleNamespace(stencil=mesh.stencil),
        ),
        area=lattice.cell_area,
        prescribed_current_field=response,
        grid_poloidal_field=lambda *args, **kwargs: response.poloidal_field(),
    )
    operator.interpolate_grid_poloidal_field = lambda points, field: (
        ForwardFluxOperator.interpolate_grid_poloidal_field(operator, points, field)
    )
    operator.boundary_poloidal_field = lambda *args, **kwargs: (
        ForwardFluxOperator.boundary_poloidal_field(operator, *args, **kwargs)
    )
    profile = object.__new__(ForwardProfile)
    profile.operator = operator
    profile.lattice = lattice
    # One nonzero volume element holds the certificate's independently
    # integrated moments; zero-weight cells still carry the real field grid.
    volume = jnp.zeros(lattice.node_count).at[0].set(row.volume)
    field_squared = (
        jnp.asarray(row.toroidal_field_integral / row.volume)
        * jnp.asarray(lattice.node_radius) ** 2
    )
    source.core.field_function_squared = lambda *args: field_squared
    measure = ClippedIntegralMeasure(
        area=volume / (2 * jnp.pi * row.major_radius),
        volume=volume,
        radial_volume=volume * row.major_radius,
        cell_current=volume * row.plasma_current / row.volume,
        pressure_volume=volume * row.pressure_integral / row.volume,
        field_volume=volume * row.poloidal_field_integral / row.volume,
        masks=None,
    )
    masks = SimpleNamespace(
        core=jnp.ones(lattice.node_count, dtype=bool),
        psi_norm=jnp.zeros(lattice.node_count),
    )
    topology = SimpleNamespace(
        flux_span=jnp.asarray(1.0), axis=jnp.asarray([case.major_radius, 0.0])
    )
    profile._integral_state = lambda *args, **kwargs: (
        SimpleNamespace(cell_current=measure.cell_current),
        measure,
        masks,
        topology,
        None,
    )
    profile._lcfs_polyline = lambda *args: (
        jnp.asarray(contour),
        jnp.asarray(len(contour)),
    )
    profile.current_moment_observation = lambda *args, **kwargs: SimpleNamespace(
        plasma_current=jnp.asarray(row.plasma_current),
        centroid_r=jnp.asarray(row.major_radius),
        centroid_z=jnp.asarray(0.0),
    )
    state = jnp.zeros(lattice.node_count)
    return profile, state, row, contour, mesh


def test_observed_matches_the_certificate_contour_route():
    """The observed side reproduces the exact-field route within its grid error."""
    certificate = json.loads(CERTIFICATE.read_text())
    profile, state, row, contour, _mesh = _profile(certificate["grid_resolution"])
    context = ConstraintContext(state, None, jnp.asarray(row.plasma_current), None)
    observed = float(ExternalShafranovConstraint().observed(profile, context, None)[0])
    exact_fields = cerfon_freidberg_single_null().gradient(contour)
    integrals = shafranov_contour_integrals(
        jnp.asarray(contour),
        -exact_fields[:, 1] / contour[:, 0],
        exact_fields[:, 0] / contour[:, 0],
        1.0 / contour[:, 0],
        len(contour),
    )
    expected = float(
        beta_p_plus_half_internal_inductance(
            integrals,
            row.pressure_integral,
            row.toroidal_field_integral,
            row.major_radius,
            row.plasma_current,
        )
    )
    print(
        f"observed={observed:.12g} exact_field_contour={expected:.12g} "
        f"gap={abs(observed - expected):.6g} "
        f"volume_definition={certificate['exact']:.12g} "
        f"certificate_plateau={certificate['plateau_absolute']:.12g}"
    )
    assert expected == pytest.approx(certificate["analytic_route_value"], abs=1e-10)
    assert observed == pytest.approx(expected, abs=1e-5)


def test_moving_contour_reader_matches_the_fixed_stencil_and_differentiates():
    """The JAX reader uses the shared-node polynomial and follows the boundary."""
    profile, _state, _row, contour, mesh = _profile(21)
    field = profile.operator.grid_poloidal_field(None)
    points = jnp.asarray(contour[::200])
    expected = mesh.shared_node_flux_stencil(np.asarray(points))(field.vertical)

    def sampled(offset):
        return profile.operator.interpolate_grid_poloidal_field(
            points + jnp.stack((offset, jnp.asarray(0.0))), field
        ).vertical

    np.testing.assert_allclose(sampled(0.0), expected, atol=1e-14, rtol=1e-14)
    derivative = jax.jacfwd(sampled)(jnp.asarray(0.0))
    difference = (sampled(1e-6) - sampled(-1e-6)) / 2e-6
    np.testing.assert_allclose(derivative, difference, atol=1e-9, rtol=1e-6)
    assert np.max(np.abs(derivative)) > 1e-5


def test_toroidal_volume_payload_replaces_the_solved_state_term():
    """An external toroidal-volume measurement changes the actual functional."""
    profile, state, row, _contour, _mesh = _profile(21)
    context = ConstraintContext(state, None, jnp.asarray(row.plasma_current), None)
    constraint = ExternalShafranovConstraint()
    baseline = constraint.observed(profile, context, None)
    external = constraint.observed(
        profile, context, jnp.asarray(row.toroidal_field_integral)
    )
    np.testing.assert_allclose(external, baseline, atol=1e-10, rtol=1e-10)
    dropped = constraint.observed(profile, context, jnp.asarray(0.0))
    assert float(jnp.abs(dropped - baseline)[0]) > 1.0


def test_packed_contour_count_wraps_inside_the_live_prefix():
    """NaN padding does not enter the fourth-order tangent or its gradient."""
    angles = jnp.linspace(0, 2 * jnp.pi, 65, endpoint=False)
    contour = jnp.stack((2 + 0.4 * jnp.cos(angles), 0.6 * jnp.sin(angles)), axis=1)
    radial, vertical, toroidal = jnp.sin(angles), jnp.cos(angles), 1 / contour[:, 0]
    expected = shafranov_contour_integrals(contour, radial, vertical, toroidal, 65)
    padded = [
        jnp.pad(
            value,
            ((0, 7), (0, 0)) if value.ndim == 2 else ((0, 7),),
            constant_values=jnp.nan,
        )
        for value in (contour, radial, vertical, toroidal)
    ]
    actual = jax.jit(
        lambda *args: tuple(vars(shafranov_contour_integrals(*args)).values())
    )(*padded, jnp.asarray(65))
    for value, name in zip(actual, expected.__dataclass_fields__, strict=True):
        np.testing.assert_allclose(
            value, getattr(expected, name), rtol=1e-12, atol=1e-10
        )


def test_observed_follows_the_trial_boundary_under_autodiff():
    """The constraint carries a nonzero boundary derivative through the integral."""
    profile, state, row, contour, _mesh = _profile(21)
    profile._lcfs_polyline = lambda flux, *args: (
        jnp.asarray(contour) + jnp.stack((flux[0], jnp.asarray(0.0))),
        jnp.asarray(len(contour)),
    )

    def observed(offset):
        return ExternalShafranovConstraint().observed(
            profile,
            ConstraintContext(
                state.at[0].set(offset), None, jnp.asarray(row.plasma_current), None
            ),
            None,
        )[0]

    derivative = float(jax.jacfwd(observed)(jnp.asarray(0.0)))
    difference = float((observed(1e-6) - observed(-1e-6)) / 2e-6)
    assert np.isfinite(derivative)
    assert abs(derivative) > 1e-5
    assert derivative == pytest.approx(difference, rel=1e-3)


def test_plasma_field_blocks_are_retained_from_the_flux_kernel_pass(monkeypatch):
    """The receipt operator carries total field without a second kernel pass."""
    from benchmarks import efit_forward_parity_slice as builder

    calls = []

    def kernel(radius, height, source_r, source_z, dr, dz):
        calls.append((source_r, source_z))
        return radius + source_r, height + source_z + 1.0, 2 * radius + source_r

    monkeypatch.setattr(builder, "hybrid_greens", kernel)
    targets = np.asarray([[1.0, 0.1], [1.2, 0.2]])
    sources = np.asarray([[1.1, 0.0], [1.3, 0.1]])
    blocks = {}
    flux = builder._plasma_response(targets, sources, 0.1, 0.1, field_blocks=blocks)
    assert len(calls) == len(sources)
    np.testing.assert_array_equal(flux, targets[:, :1] + sources[None, :, 0])
    np.testing.assert_array_equal(
        blocks["Br"], targets[:, 1:] + sources[None, :, 1] + 1
    )
    np.testing.assert_array_equal(
        blocks["Bz"], 2 * targets[:, :1] + sources[None, :, 0]
    )


def test_figure_save_refuses_clipped_and_overlapping_text(tmp_path):
    """The artifact check accepts a clear label and refuses both layout defects."""
    import matplotlib.pyplot as plt

    from benchmarks.shafranov_contour_receipt import _artifact

    figure = plt.figure(figsize=(14, 7.2))
    figure.text(0.5, 0.5, "contour observation", fontsize=14)
    path = tmp_path / "contour.svg"
    _artifact(figure, path)
    assert 'width="31.1cm"' in path.read_text()
    figure = plt.figure(figsize=(14, 7.2))
    figure.text(0.5, 0.5, "contour observation", fontsize=14)
    second = figure.text(0.5, 0.5, "overlap", fontsize=14)
    with pytest.raises(ValueError, match="text overlaps"):
        _artifact(figure, tmp_path / "overlap.svg")
    second.remove()
    figure.text(1.0, 1.0, "outside canvas", fontsize=14)
    with pytest.raises(ValueError, match="outside canvas"):
        _artifact(figure, tmp_path / "clipped.svg")
    assert not (tmp_path / "clipped.svg").exists()
    assert not (tmp_path / "overlap.svg").exists()
    plt.close(figure)


def test_grid_field_reader_selects_the_carriers_grid_prefix():
    """Wall response rows remain in the carrier but do not enter interpolation."""
    from nova.equilibrium.forward_operator import PoloidalField

    full = PoloidalField(jnp.asarray([1.0, 2.0, 30.0]), jnp.asarray([4.0, 5.0, 60.0]))
    operator = SimpleNamespace(
        grid=SimpleNamespace(node_number=2),
        prescribed_field=SimpleNamespace(poloidal_field=lambda *args: full),
        cell_current_moments=lambda *args: None,
    )
    actual = ForwardFluxOperator.grid_poloidal_field(operator, jnp.zeros(2))
    np.testing.assert_array_equal(actual.radial, [1.0, 2.0])
    np.testing.assert_array_equal(actual.vertical, [4.0, 5.0])


def test_structured_boundary_requests_a_complete_contour_and_refuses_a_missing_ray(
    monkeypatch,
):
    """A topology-only read has no radii; the integral needs a closed ray set."""
    import nova.equilibrium.forward_operator as module

    profile, state, row, _contour, _mesh = _profile(21)
    operator = profile.operator
    _, _, masks, topology, _ = profile._integral_state(state)
    topology.wall_point = jnp.asarray([2.0, 0.0])
    topology.wall_point_flux = jnp.asarray(0.0)
    operator.moment_geometry = None
    operator.physical_node_number = state.size
    operator.connectivity_grid_axes = lambda: (
        jnp.asarray(profile.lattice.radius),
        jnp.asarray(profile.lattice.height),
        profile.lattice.shape,
    )
    operator.topology = SimpleNamespace(
        split_flux_map=lambda physical: (physical, jnp.zeros(2))
    )
    operator._fixed_design_topology = SimpleNamespace(grid=lambda flux: (None, None))
    operator._null_flux_pool = lambda flux: flux
    operator.connectivity_axis_seed = lambda axis: (None, jnp.ones(state.size, bool))
    operator.wall = SimpleNamespace(coordinate=jnp.asarray([[1.0, -1.0], [3.0, 1.0]]))
    operator.wall_unit_offsets = jnp.asarray([0, 2])
    operator.wall_unit_closed = jnp.asarray([True])
    operator._wall_unit_vessel = jnp.asarray([True])
    operator._connectivity_read = lambda *args, **kwargs: (
        ForwardFluxOperator._connectivity_read(operator, *args, **kwargs)
    )
    missing_ray = False
    requests = []

    def boundary_read(*args, **kwargs):
        angles = args[9]
        requests.append((args[8], angles.size))
        radii = jnp.full(angles.shape, 0.2)
        if missing_ray and angles.size:
            radii = radii.at[23].set(jnp.nan)
        return {"radii": radii, "found": jnp.asarray(True)}

    monkeypatch.setattr(module, "traced_boundary_read", boundary_read)
    profile._lcfs_polyline = lambda *args: ForwardProfile._lcfs_polyline(profile, *args)
    # The shared labelling path continues to accept the topology-only request.
    legacy_contour, legacy_count = profile._lcfs_polyline(state, masks, topology)
    assert legacy_contour.shape == (0, 2)
    assert int(legacy_count) == 0
    assert requests[-1] == (2, 0)

    sampled = []
    boundary_field = operator.boundary_poloidal_field

    def capture_boundary(*args, **kwargs):
        sampled.append(np.asarray(args[1]))
        return boundary_field(*args, **kwargs)

    operator.boundary_poloidal_field = capture_boundary
    assert np.isfinite(profile.shafranov_observation(state, row.plasma_current))
    assert requests[-1] == (512, 2001)
    assert sampled[-1].shape == (2001, 2)
    np.testing.assert_allclose(
        np.linalg.norm(sampled[-1] - np.asarray(topology.axis), axis=1), 0.2
    )

    missing_ray = True
    assert np.isnan(profile.shafranov_observation(state, row.plasma_current))
    assert requests[-1] == (512, 2001)
    shared_contour, shared_count = profile._lcfs_polyline(state, masks, topology)
    np.testing.assert_array_equal(shared_contour, legacy_contour)
    assert int(shared_count) == int(legacy_count)


def test_receipt_records_a_refused_observation_without_a_difference():
    """An invalid contour remains a visible refused row beside archived EFIT."""
    from benchmarks.shafranov_contour_receipt import _comparison

    entry = {
        "magnetics_implied_combination": None,
        "efit_own_combination": 0.75,
        "commensurability": {"rescaled_efit_combination": 0.5},
    }
    result = _comparison(entry, "boundary has a missing ray")
    assert result["status"] == "refused"
    assert result["refusal_cause"] == "boundary has a missing ray"
    assert result["observed_contour_combination"] is None
    assert result["observed_minus_archived_efit"] is None
    assert result["observed_minus_efit_on_nova_convention"] is None
    assert result["efit_on_nova_convention"] == 0.5


def test_shared_lcfs_keeps_partial_ray_packing():
    """Labelling packs found rays without inheriting the observation refusal."""
    from nova.equilibrium.labels import LCFS_ANGLES

    radii = jnp.full((8,), 0.2).at[3].set(jnp.nan)
    profile = object.__new__(ForwardProfile)
    profile.operator = SimpleNamespace(
        moment_geometry=None,
        physical_node_number=1,
        _connectivity_read=lambda *args, **kwargs: {
            "radii": radii,
            "found": jnp.asarray(True),
        },
    )
    topology = SimpleNamespace(axis=jnp.asarray([1.0, 0.0]))
    contour, count = profile._lcfs_polyline(jnp.zeros(1), None, topology)
    assert int(count) == 7
    assert contour.shape == (8, 2)
    assert np.isfinite(np.asarray(contour)[:7]).all()
    assert np.isnan(np.asarray(contour)[7]).all()
    np.testing.assert_allclose(
        contour[3],
        topology.axis
        + 0.2 * np.asarray([np.cos(LCFS_ANGLES[4]), np.sin(LCFS_ANGLES[4])]),
    )
