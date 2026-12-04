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

from scripts.west_measurement_validation import audit_tables, measure, sign_audit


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


def diagnostics_for(angles):
    return {
        "probes": [
            {"radius": 0.0, "height": 0.0, "angle": a, "toroidal": False}
            for a in angles
        ]
    }


def test_projection_is_the_data_dictionary_convention():
    components = np.array([[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]])
    angles = np.array([0.0, np.pi / 2, np.arctan2(4.0, 3.0)])
    projected = measure.project(components, angles)
    np.testing.assert_allclose(projected[0], 1.0)
    np.testing.assert_allclose(projected[1], -1.0)
    np.testing.assert_allclose(projected[2], -1.4)


def test_the_audit_reuses_the_measurement_projection_and_derangements():
    """One owner for the projection and the pairing control, not a second copy."""
    assert not hasattr(sign_audit, "projected")
    assert not hasattr(sign_audit, "derangements")
    drawn = []

    def spy(count, draws, seed=7):
        drawn.append((count, draws, seed))
        yield from original(count, draws, seed=seed)

    original = measure.derangements
    measured, air, field = synthetic(c=0.6, noise=0.01)
    try:
        measure.derangements = spy
        sign_audit.shuffle_control(measured, air, field, draws=3)
    finally:
        measure.derangements = original
    assert drawn == [(len(field), 3, 11)]


def test_scratch_arms_separate_a_swap_from_a_negation():
    """Negating the field and negating the projection are one operation.

    Both produce the same probe values, so the audit carries one arm for them
    and the component swap is the arm that can tell an orientation error from a
    sign error.
    """
    measured, air, field = synthetic(c=0.7)
    angles = np.zeros(len(field))
    components = np.column_stack((field, 2.0 * field))
    arms = sign_audit.scratch_arms(measured, air, components, diagnostics_for(angles))
    assert "field_sign_flipped" not in arms
    assert "projection_sign_flipped" not in arms
    np.testing.assert_allclose(arms["as_built"]["slope"], 0.7, rtol=1e-9)
    np.testing.assert_allclose(arms["negated"]["slope"], -0.7, rtol=1e-9)
    np.testing.assert_allclose(arms["components_swapped"]["slope"], 0.35, rtol=1e-9)


def test_gain_fit_recovers_a_planted_gain_and_coefficient():
    generator = np.random.default_rng(5)
    air = generator.normal(size=80)
    field = generator.normal(size=80)
    measured = 0.001 + 0.7 * air + 0.25 * field + 0.002 * generator.normal(size=80)
    row = audit_tables.gain_fit(measured, air, field)
    np.testing.assert_allclose(row["gain"], 0.7, rtol=5e-3)
    np.testing.assert_allclose(row["slope"], 0.25, rtol=5e-3)
    assert row["gain_error"] > 0.0 and row["slope_error"] > 0.0


def test_affine_fit_reports_the_covariance_of_a_noiseless_fit():
    field = np.linspace(-1, 1, 100)
    measured = 2.0 + 3.0 * field
    fit = sign_audit.affine_fit(field, measured)
    np.testing.assert_allclose(fit["slope"], 3.0, rtol=1e-12)
    np.testing.assert_allclose(fit["offset"], 2.0, rtol=1e-12)
    assert fit["slope_error"] < 1e-12


def test_the_group_selectors_partition_the_census():
    """Every census coil lands in exactly one group, whatever its case.

    The divertor exclusion is compared lowercased, so a mixed-case divertor name
    is excluded from the other-PF group; a comparison against original-case
    names would put every divertor drive into that group as well and change
    every per-group coefficient without announcing it.
    """
    names = ["A", "Bh", "Db", "Divertor_top1_HFS", "divertor_low", "Fh"]
    selector = sign_audit.group_selector(names)
    members = [name for group in selector.values() for name in group]
    assert sorted(members) == sorted(names)
    assert len(members) == len(set(members))
    assert selector["solenoid"] == ["A"]
    assert set(selector["divertor"]) == {"Divertor_top1_HFS", "divertor_low"}
    assert "Divertor_top1_HFS" not in selector["other"]
    assert "divertor_low" not in selector["other"]


@pytest.mark.slow
def test_the_paramagnetic_direction_is_the_sign_of_the_coefficient():
    """The direction claim, tested where it can fail in milliseconds.

    The sphere solve itself pins the same direction against a closed form, but
    it takes more than the suite's per-test bound on the CPU lane even at a
    coarse mesh, so it runs as the audit's own control and as the landed
    tests/test_magnetisation.py sphere test rather than here. What is testable
    cheaply is the property those solves rest on: a positive coefficient adds
    field along the magnetisation, a negative one opposes it.
    """
    measured, air, field = synthetic(c=0.5)
    with_positive = sign_audit.score_arm(measured, air + field)
    with_negative = sign_audit.score_arm(measured, air - field)
    assert with_positive["rms_mT"] < with_negative["rms_mT"]
    assert with_positive["correlation"] > 0.9
