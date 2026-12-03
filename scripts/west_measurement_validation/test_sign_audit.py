"""Guards for the iron-field sign audit's fitting and convention arithmetic.

The audit's subject is a number fitted from measurement, so the properties
that make the fit mean anything are tested on synthetic vectors where the
answer is known: the coefficient recovers a planted value, a deranged iron
vector carries no signal, and the scaling is stated in the units the receipt
reports.  The analytic controls themselves are heavy solves and are marked
slow; the fast gate runs this file and never touches a mesh.
"""

import numpy as np
import pytest

from scripts.west_measurement_validation import sign_audit


def synthetic(c=0.5, offset=0.002, noise=0.0, seed=3):
    generator = np.random.default_rng(seed)
    field = generator.normal(size=55)
    air = generator.normal(size=55)
    measured = air + offset + c * field + noise * generator.normal(size=55)
    return measured, air, field


def test_coefficient_recovers_the_planted_value():
    measured, air, field = synthetic(c=-0.8, offset=0.003)
    row = sign_audit.coefficient(measured, air, field)
    np.testing.assert_allclose(row["slope"], -0.8, rtol=1e-10)
    np.testing.assert_allclose(row["offset"], 0.003, rtol=1e-10)
    assert row["rms_mT"] < 1e-9
    assert row["slope_error"] >= 0.0


def test_coefficient_without_offset_recovers_the_planted_value():
    measured, air, field = synthetic(c=0.4, offset=0.0)
    row = sign_audit.coefficient(measured, air, field, offset=False)
    np.testing.assert_allclose(row["slope"], 0.4, rtol=1e-10)
    assert row["offset"] == 0.0


def test_sign_flip_negates_the_coefficient():
    measured, air, field = synthetic(c=0.7)
    row = sign_audit.coefficient(measured, air, -field)
    np.testing.assert_allclose(row["slope"], -0.7, rtol=1e-10)


def test_deranged_iron_carries_no_signal():
    measured, air, field = synthetic(c=0.6, offset=0.001, noise=0.01)
    control = sign_audit.shuffle_control(measured, air, field, draws=40)
    true = sign_audit.coefficient(measured, air, field)
    assert abs(control["slope_mean"]) < 0.05
    assert control["draws"] == 40
    # Breaking the pairing destroys the signal: the deranged fit is far worse
    # than the same fit on the real probe-to-field pairing.
    assert true["rms_mT"] < control["rms_minimum_mT"] / 10


def test_projection_is_the_stored_orientation_convention():
    components = np.array([[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]])
    angles = np.array([0.0, np.pi / 2, np.arctan2(4.0, 3.0)])
    projected = sign_audit.projected(components, angles)
    np.testing.assert_allclose(projected[0], 1.0)
    np.testing.assert_allclose(projected[1], 1.0)
    np.testing.assert_allclose(projected[2], 5.0)


def test_affine_fit_reports_the_covariance_of_a_noiseless_fit():
    field = np.linspace(-1, 1, 100)
    measured = 2.0 + 3.0 * field
    fit = sign_audit.affine_fit(field, measured)
    np.testing.assert_allclose(fit["slope"], 3.0, rtol=1e-12)
    np.testing.assert_allclose(fit["offset"], 2.0, rtol=1e-12)
    assert fit["slope_error"] < 1e-12


@pytest.mark.slow
def test_sphere_control_pins_the_paramagnetic_direction():
    control = sign_audit.sphere_control()
    assert control["interior_magnetisation_positive"]
    assert control["interior_amplification"] > 1.0
    assert control["dipole_ratio"] > 0.9
