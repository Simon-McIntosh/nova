"""Guards for the iron-sign re-audit's projective check and its group fit.

The audit's subject is a number fitted from measurement and a sign read off an
analytic field, so both are tested where the answer is known without a mesh: a
planted group coefficient must come back, and a closed-form dipole passed
through ``measure.project`` must agree with the dictionary formula written out
in the test, while a sign-flipped or component-swapped field must not.  The
analytic sphere itself is a heavy solve and runs in the driver, not here; what
is tested here is that the driver asks for a second solve with the drive
reversed rather than reusing the first arm's field.
"""

import numpy
import pytest

from scripts.west_measurement_validation import iron_sign_dd, measure, sign_audit


def synthetic(**coefficients):
    generator = numpy.random.default_rng(5)
    air = generator.normal(size=55)
    groups = {name: generator.normal(size=55) for name in coefficients}
    measured = air + 0.004
    for name, value in coefficients.items():
        measured = measured + value * groups[name]
    return measured, air, groups


def test_group_row_recovers_a_planted_coefficient():
    measured, air, groups = synthetic(solenoid=-0.9)
    row = iron_sign_dd.group_row(measured, air, groups["solenoid"])
    numpy.testing.assert_allclose(row["as_built"]["slope"], -0.9, rtol=1e-10)
    numpy.testing.assert_allclose(row["gain_fitted"]["gain"], 1.0, rtol=1e-10)
    numpy.testing.assert_allclose(row["gain_fitted"]["slope"], -0.9, rtol=1e-10)
    assert row["sigma_to_minus_one"] == pytest.approx(
        0.1 / row["as_built"]["slope_error"]
    )


def test_group_row_sees_a_coefficient_of_minus_one():
    """The value a sign error would produce is recovered as such, not biased."""
    measured, air, groups = synthetic(solenoid=-1.0)
    row = iron_sign_dd.group_row(measured, air, groups["solenoid"])
    numpy.testing.assert_allclose(row["as_built"]["slope"], -1.0, rtol=1e-10)
    # The fit is exact, so the slope's error collapses and the distance to
    # minus one is floating-point noise; what the row must show is that the
    # coefficient is nowhere near zero, where the iron arm would be absent.
    assert abs(row["sigma_to_zero"]) > 1e6


def closed_form(points, moment):
    """The z-directed dipole's field, written out independently of the package."""
    points = numpy.asarray(points, dtype=float)
    distance = numpy.linalg.norm(points, axis=1)
    unit = points / distance[:, None]
    vector = numpy.array([0.0, moment])
    mu0 = 4e-7 * numpy.pi
    return (
        mu0
        / (4 * numpy.pi)
        * (3 * (unit @ vector)[:, None] * unit - vector[None, :])
        / distance[:, None] ** 3
    )


def test_the_projective_check_accepts_the_closed_form_through_project():
    """The projection is compared with the dictionary formula, not with itself.

    Both the field and the expected probe values are computed here from the
    dipole's closed form, so the assertion fails if ``measure.project`` flips
    its sign, swaps the components, or reads the angle as a sine: each of those
    changes the left-hand side against an expectation this test does not take
    from the package.
    """
    points = numpy.array([[0.2, 1.0], [1.0, 0.3], [1.5, 0.5]])
    angles = numpy.array([numpy.pi / 2, 0.0, 0.4])
    field = closed_form(points, 2.5e3)
    expected = field[:, 0] * numpy.cos(angles) - field[:, 1] * numpy.sin(angles)
    projected = measure.project(field, angles)
    numpy.testing.assert_allclose(projected, expected, rtol=1e-12, atol=0.0)
    # A right-angle probe records minus the dipole's vertical component, and
    # the dipole's field on its own axis points with the moment.
    assert projected[0] < 0.0
    former = field[:, 0] * numpy.cos(angles) + field[:, 1] * numpy.sin(angles)
    assert not numpy.allclose(projected, former)


def test_the_projective_check_refuses_a_sign_flipped_field():
    """The declared control: a flipped iron field must not pass the check."""
    points = numpy.array([[0.2, 1.0], [1.0, 0.3], [1.5, 0.5]])
    angles = numpy.array([numpy.pi / 2, 0.0, 0.4])
    reference = measure.project(sign_audit.dipole_exact(points, 1.0), angles)
    flipped = measure.project(-sign_audit.dipole_exact(points, 1.0), angles)
    ratio = flipped / reference
    assert numpy.allclose(ratio, -1.0)
    assert not numpy.any(numpy.isclose(ratio, 1.0))


def test_the_projective_check_refuses_a_component_swap():
    points = numpy.array([[0.2, 1.0], [1.0, 0.3], [1.5, 0.5]])
    angles = numpy.array([numpy.pi / 2, 0.0, 0.5])
    exact = sign_audit.dipole_exact(points, 1.0)
    reference = measure.project(exact, angles)
    swapped = measure.project(exact[:, ::-1], angles)
    assert not numpy.allclose(swapped, reference)


def test_the_driver_reuses_the_audit_instead_of_restating_it():
    """One implementation of the sphere, the group solve and the receipt write.

    The audit and this driver both solve the same analytic case and the same
    per-group iron, so a second copy is a second answer waiting to diverge.
    """
    assert not hasattr(iron_sign_dd, "save")
    assert "sphere_state" in iron_sign_dd.sphere_case.__code__.co_names
    assert "group_iron" in iron_sign_dd.group_solves.__code__.co_names


def test_the_group_figure_reuses_the_sign_figure_style():
    from scripts.west_measurement_validation import (
        plot_iron_group_fit,
        plot_iron_sign_fit,
    )

    assert plot_iron_group_fit.SUBJECT == plot_iron_sign_fit.FITTED
    assert plot_iron_group_fit.SECOND == plot_iron_sign_fit.AIR
    assert plot_iron_group_fit.REFERENCE == plot_iron_sign_fit.LIMIT
    assert plot_iron_group_fit.style is plot_iron_sign_fit.style


def test_the_analytic_case_solves_the_drive_in_both_directions(monkeypatch):
    """The reversed arm must come from a second solve, not from negating the first
    arm's field.  A planted state makes the call sequence visible without a mesh.
    """
    drives = []

    def planted(
        probes,
        mu=1000.0,
        cells=0.1,
        tolerance=1e-10,
        iterations=30,
        basis="linear",
        drive=1.0,
    ):
        drives.append((basis, drive, tuple(numpy.asarray(probes).ravel())))
        field = drive * numpy.array([[0.0, -1e-5], [0.0, -1e-5], [0.0, -1e-5]])
        return dict(
            mu=mu,
            drive=drive,
            basis=basis,
            converged=True,
            termination="planted",
            iterations=4,
            cells=8,
            interior_amplification=2.994 * drive,
            interior_exact_amplification=3 * mu / (mu + 2) * drive,
            interior_relative_error=0.0,
            magnetisation_parallel_to_drive=drive > 0,
            magnetisation_mean=drive,
            dipole_moment_A_m2=1.0,
            field=field,
            exact=field.copy(),
        )

    monkeypatch.setattr(sign_audit, "sphere_state", planted)
    row = iron_sign_dd.sphere_case()
    assert [entry[1] for entry in drives] == [1.0, -1.0]
    assert row["drive_reversed_solve"]["magnetisation_antiparallel_to_original"]
    assert row["drive_reversed_solve"]["iterations"] == 4
    assert row["drive_reversed_solve"]["field_antisymmetry_error"] == 0.0
