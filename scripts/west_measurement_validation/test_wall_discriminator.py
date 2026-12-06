"""Guards for the wall-contour discriminator arm.

The gate this file exists for is the planted-current recovery: a synthetic wall
current added to the probe data must come back out of the arm-1 joint fit with
the gain and offset that were planted beside it.  A fit that silently dropped
the wall column, or scaled it by the common gain, would not return the planted
ampere value, so leaving the plant out of the synthetic data makes the test fail
rather than pass.
"""

import numpy as np
import pytest

from scripts.west_measurement_validation import coil_gap, wall_discriminator


def synthetic_case():
    """Return a two-coil census, probe points and an open wall contour."""
    census = [
        dict(name="A", r=1.0, z=0.0, dr=0.6, dz=1.2, nturn=10.0),
        dict(name="Bh", r=3.0, z=0.5, dr=0.3, dz=0.6, nturn=4.0),
    ]
    currents = {"A": 3.0, "Bh": 2.0}
    points = np.array(
        [
            [1.10, -0.30],
            [1.15, 0.25],
            [1.25, -0.15],
            [1.35, 0.10],
            [1.45, 0.60],
            [1.60, -0.55],
            [2.10, 0.10],
            [1.30, 0.40],
        ]
    )
    angles = np.array([0.0, 0.3, 0.1, -0.35, 0.9, -0.2, 1.2, 0.25])
    contour = np.array([[1.02, -0.9], [1.42, -0.9], [1.42, 0.9], [1.02, 0.9]])
    prediction = coil_gap.project(
        points, angles, coil_gap.build_filaments(currents, census=census)
    )
    basis = coil_gap.wall_basis(points, angles, contour)
    return points, angles, currents, census, prediction, basis


def test_arm_one_recovers_a_planted_wall_current():
    """The declared gate: a planted wall current comes back with its gain."""
    points, angles, currents, census, prediction, basis = synthetic_case()
    offset = 2.0e-3
    gain = 0.55
    planted = -9.5e4
    measured = offset + gain * prediction + planted * basis
    row = wall_discriminator.wall_arm(
        points, angles, measured, currents, basis, census=census
    )
    np.testing.assert_allclose(row["gain"], gain, rtol=1e-9)
    np.testing.assert_allclose(row["offset_T"], offset, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(row["wall_current_A"], planted, rtol=1e-9)
    assert row["calibrated_rms_mT"] == pytest.approx(0.0, abs=1e-9)


def test_the_gain_held_at_one_recovers_the_planted_offset_and_wall_current():
    points, angles, currents, census, prediction, basis = synthetic_case()
    offset = -1.5e-3
    planted = 4.2e4
    measured = offset + prediction + planted * basis
    row = wall_discriminator.wall_arm(
        points, angles, measured, currents, basis, census=census
    )
    np.testing.assert_allclose(row["gain_one"]["offset_T"], offset, rtol=1e-9)
    np.testing.assert_allclose(row["gain_one"]["wall_current_A"], planted, rtol=1e-9)
    assert row["gain_one"]["rms_mT"] == pytest.approx(0.0, abs=1e-9)


def test_the_fitted_wall_current_does_not_absorb_a_common_gain():
    """A gain error must go to the gain column, not to the wall current."""
    points, angles, currents, census, prediction, basis = synthetic_case()
    measured = 0.5 * prediction
    row = wall_discriminator.wall_arm(
        points, angles, measured, currents, basis, census=census
    )
    np.testing.assert_allclose(row["gain"], 0.5, rtol=1e-9)
    np.testing.assert_allclose(row["wall_current_A"], 0.0, atol=1e-6)


def test_entry_matching_recovers_the_coil_map_and_refuses_a_mismatch():
    coils = wall_discriminator.ENTRY_COIL_ORDER
    pf = {name: 100.0 * (index + 1) + 0.25 for index, name in enumerate(coils)}
    pf.update({name: 436.0 for name in wall_discriminator.DIVERTOR_TOP})
    pf.update({name: 429.0 for name in wall_discriminator.DIVERTOR_BOTTOM})
    rows = [
        dict(measured_A=436.0, fitted_A=315.0),
        dict(measured_A=436.0, fitted_A=315.0),
        dict(measured_A=436.0, fitted_A=315.0),
        dict(measured_A=429.0, fitted_A=319.0),
        dict(measured_A=429.0, fitted_A=319.0),
        dict(measured_A=429.0, fitted_A=319.0),
    ]
    for name in reversed(coils):
        rows.append(dict(measured_A=pf[name], fitted_A=2.0 * pf[name]))
    mapping = wall_discriminator.match_entries(dict(rows=rows), pf)
    expected = {name: 6 + list(reversed(coils)).index(name) for name in coils}
    assert mapping["coils"] == expected

    pf_bad = dict(pf)
    pf_bad["Db"] += 5.0
    with pytest.raises(ValueError):
        wall_discriminator.match_entries(dict(rows=rows), pf_bad)
