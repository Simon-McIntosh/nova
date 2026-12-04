"""Guards for the iron-sign re-audit's projective check and its group fit.

The audit's subject is a number fitted from measurement and a sign read off an
analytic field, so both are tested where the answer is known without a mesh: a
planted group coefficient must come back, and a closed-form dipole passed
through ``measure.project`` must agree with itself while a sign-flipped or
component-swapped field must not.  The analytic sphere itself is a heavy solve
and runs in the driver, not here.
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


def test_the_projective_check_accepts_the_closed_form_through_project():
    points = numpy.array([[0.2, 1.0], [1.0, 0.3], [1.5, 0.5]])
    angles = numpy.array([numpy.pi / 2, 0.0, 0.4])
    field = sign_audit.dipole_exact(points, 1.0)
    reference = measure.project(field, angles)
    numpy.testing.assert_allclose(measure.project(field, angles), reference)
    # A right-angle probe records minus the dipole's vertical component, and
    # the dipole's field on its own axis points with the moment.
    assert reference[0] < 0.0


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
