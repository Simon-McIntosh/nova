"""Guards for the fitted-current arm and its as-read reproduction.

The arm reads imas-efit's solver-fitted coil currents from one standalone
equilibrium entry and scores them through nova's air-core model.  Two things
must be true or the arm measures nothing: the entry must be the pinned file, and
every entry must carry the coil its measured value says it does.  Both are
asserted here against the measured ``pf_active`` currents rather than against a
map the arm itself supplies.

The reproduction is the declared negative control: feeding the entry's as-read
currents must return the landed coil-gap as-built gain 0.1982 and calibrated RMS
17.408 mT.  Scaling one coil's current by 1.01 moves the raw residual far
outside the reproduction tolerance, so the test fails if the as-read path ever
stops carrying the currents it claims to.
"""

import numpy as np
import pytest

from scripts.west_measurement_validation import coil_gap, fitted_currents, inputs


@pytest.fixture(scope="module")
def record():
    """Read the fitted entry, its mapping and the scored arms once."""
    fitted = fitted_currents.read_fitted(fitted_currents.FITTED_ENTRY)
    pf_currents = fitted_currents.interpolated_currents(
        fitted_currents.SLICE["path"], fitted_currents.SLICE["time"]
    )
    groups = fitted_currents.divertor_groups(fitted)
    diagnostics = coil_gap.diagnostics(
        fitted_currents.SLICE["path"], fitted_currents.SLICE["time"]
    )
    currents = dict(
        as_read=fitted_currents.as_read_currents(fitted, groups),
        fitted_divertor_arm_measured=fitted_currents.fitted_currents(
            fitted, groups, "measured"
        ),
    )
    scores = {
        name: fitted_currents.score_slice(diagnostics, value)
        for name, value in currents.items()
    }
    return dict(
        fitted=fitted,
        pf_currents=pf_currents,
        groups=groups,
        currents=currents,
        scores=scores,
    )


def test_the_fitted_entry_carries_the_pinned_hash():
    digest = fitted_currents.sha256(fitted_currents.FITTED_ENTRY / "equilibrium.h5")
    assert digest.startswith(fitted_currents.FITTED_SHA256_PREFIX), digest


def test_every_entry_matches_the_coil_its_measured_value_names(record):
    mapping = fitted_currents.check_entry_map(record["fitted"], record["pf_currents"])
    assert len(mapping["coils"]) == 9
    for coil, index in mapping["coils"].items():
        row = record["fitted"]["rows"][index]
        np.testing.assert_allclose(
            row["measured_A"],
            record["pf_currents"][coil],
            atol=fitted_currents.MEASURED_MATCH_TOLERANCE_A,
        )


def test_the_divertor_entries_carry_two_measured_currents(record):
    rows = record["fitted"]["rows"]
    top = [
        rows[index]["measured_A"] for index in fitted_currents.DIVERTOR_ENTRIES["top"]
    ]
    bottom = [
        rows[index]["measured_A"]
        for index in fitted_currents.DIVERTOR_ENTRIES["bottom"]
    ]
    assert max(top) - min(top) < 0.01
    assert max(bottom) - min(bottom) < 0.01
    assert abs(top[0] - bottom[0]) > 1.0
    np.testing.assert_allclose(
        top[0], record["pf_currents"]["Divertor_top1_HFS"], atol=1e-3
    )
    np.testing.assert_allclose(
        bottom[0], record["pf_currents"]["Divertor_bottom1_HFS"], atol=1e-3
    )


def test_every_census_coil_receives_a_current(record):
    names = {coil["name"] for coil in inputs.coil_census()}
    assert set(record["currents"]["as_read"]) == names
    assert set(record["currents"]["fitted_divertor_arm_measured"]) == names


def test_feeding_the_as_read_currents_reproduces_the_as_built_field(record):
    reference = fitted_currents.landed_reference()
    row = record["scores"]["as_read"]
    for quantity in ("raw_rms_mT", "calibrated_rms_mT", "gain"):
        difference = row[quantity] - reference[quantity]
        tolerance = fitted_currents.REPRODUCTION_TOLERANCE[quantity]
        assert abs(difference) <= tolerance, (quantity, difference, tolerance)
    assert row["gain"] == pytest.approx(0.1982, abs=0.002)
    assert row["calibrated_rms_mT"] == pytest.approx(17.408, abs=0.02)


def test_the_fitted_divertor_arm_reaches_a_gain_within_the_band(record):
    row = record["scores"]["fitted_divertor_arm_measured"]
    assert abs(row["gain"] - 1.0) < 0.15
    assert row["calibrated_rms_mT"] < fitted_currents.IMAS_EFIT_CALIBRATED_RMS_MT