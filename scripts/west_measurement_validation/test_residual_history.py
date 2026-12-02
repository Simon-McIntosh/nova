"""Guard the residual history's decomposition and the record it landed.

The attribution is only worth what the arithmetic behind it is worth, so the
tests build targets whose answer is known and check the decomposition recovers
it: a residual that is exactly a combination of the current waveforms must land
in the structure block, one that is exactly a combination of their derivatives
must land in the eddy block, and a target that is exactly the pre-pulse offset
and drift must vanish once those are subtracted.  The quiet-sample picker is
checked against a synthetic window with a known quiet stretch, and the scored
sample is checked to recover an applied gain and offset exactly.

The committed contract record carries the cross-probe numbers the fragment
quotes -- per-probe shares, the pre-pulse bounds and the summary -- so a
regenerated receipt that moves them fails here rather than in prose.  The last
test keeps the module on the repository's shared helpers as its contract.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.west_measurement_validation import measure, residual_history

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "residual-history-contract.json"


def controlled(beta):
    """Return currents and their derivatives as orthogonal smooth waveforms."""
    tau = np.linspace(0.0, 1.0, 200)
    currents = np.array([np.sin((index + 1) * np.pi * tau) for index in range(beta)])
    derivatives = np.array(
        [
            (index + 1) * np.pi * np.cos((index + 1) * np.pi * tau)
            for index in range(beta)
        ]
    )
    return tau, currents, derivatives


def contract():
    return json.loads(CONTRACT.read_text())


def test_identical_current_waveforms_are_one_group():
    names = ["A", "B", "C"]
    currents = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0, 2.0, 3.0]])
    groups = residual_history.group_columns(names, currents)
    assert [group["members"] for group in groups] == [[0, 1], [2]]
    assert groups[0]["label"] == "A+B"
    assert groups[1]["label"] == "C"


def test_a_pure_structure_residual_lands_in_the_structure_block():
    tau, currents, derivatives = controlled(3)
    target = 2.0 * currents[0] - 1.5 * currents[1] + 0.7 * currents[2]
    row = residual_history.anchored(tau, currents, derivatives, target, 0.0, 0.0)
    assert row["shares"]["structure"] > 0.999
    assert row["shares"]["eddy"] < 1e-3
    assert row["rms_after_structure_mT"] < 1e-6


def test_a_pure_derivative_residual_lands_in_the_eddy_block():
    # One frequency only: at one frequency the sine and cosine families are
    # orthogonal, so a cosine target has no component the sine block can fit.
    tau, currents, derivatives = controlled(1)
    target = 0.9 * derivatives[0]
    row = residual_history.anchored(tau, currents, derivatives, target, 0.0, 0.0)
    assert row["shares"]["structure"] < 1e-6
    assert row["shares"]["eddy"] > 0.999
    assert row["rms_after_eddy_mT"] < 1e-6


def test_the_pre_pulse_offset_and_drift_are_subtracted_before_fitting():
    tau, currents, derivatives = controlled(3)
    offset, drift = 0.4, -0.3
    target = offset + drift * tau
    row = residual_history.anchored(tau, currents, derivatives, target, offset, drift)
    assert row["rms_after_anchor_mT"] < 1e-6
    assert abs(row["shares"]["structure"]) < 1e-6
    assert abs(row["shares"]["eddy"]) < 1e-6


def test_the_sequence_reports_shares_that_sum_to_at_most_one():
    tau, currents, derivatives = controlled(3)
    target = currents[0] + 0.5 * derivatives[1]
    row = residual_history.sequence(
        tau, currents, derivatives, target, ["offset, drift", "structure", "eddy"]
    )
    assert 0.9 < sum(row["shares"].values()) <= 1.0 + 1e-9
    assert row["shares"]["structure"] > row["shares"]["eddy"]


def test_the_quiet_picker_takes_the_largest_current_sample_in_the_window():
    times = np.linspace(0.0, 10.0, 101)
    # A slow floor with zero dI/dt and a fast ramp that carries the only
    # derivative, so the quiet stretch holds a non-zero current the picker
    # must choose between.
    currents = np.array(
        [0.5 + 0.01 * np.arange(times.size), 0.4 + 0.02 * np.arange(times.size)]
    )
    derivatives = np.zeros_like(currents)
    derivatives[:, 60:70] = 1e3
    record = dict(
        times=times,
        currents=currents,
        derivatives=derivatives,
        coverage=np.ones(times.size, dtype=bool),
        plasma_current=np.zeros(times.size),
    )
    quiet = residual_history.quiet(record)
    assert quiet["samples"] == 91
    assert quiet["intervals"] == [[0.0, 5.9], [7.0, 10.0]]
    assert quiet["pick"]["index"] == 100
    assert quiet["pick"]["max_abs_current_A"] == pytest.approx(2.4)


def test_scoring_recovers_an_applied_gain_and_offset():
    air = np.linspace(-1e-3, 3e-3, 55)
    gain, offset = 0.68, -3.7
    measured = 1e-3 * (offset + gain * 1e3 * air)
    record = dict(
        air=air[:, None],
        measured=measured[:, None],
        times=np.array([32.0]),
        pf_start=28.0,
    )
    pre = dict(offset=np.zeros(55), drift=np.zeros(55))
    scored = residual_history.score_sample(record, 0, pre)
    assert scored["common_gain"] == pytest.approx(gain)
    assert scored["common_offset_mT"] == pytest.approx(offset)
    assert scored["common_mT"] == pytest.approx(0.0, abs=1e-9)
    assert scored["raw_mT"] == pytest.approx(measure.rmse(1e3 * air, 1e3 * measured))


def test_scoring_adds_the_pre_pulse_offset_and_drift():
    air = np.linspace(-1e-3, 3e-3, 55)
    offset, drift = 2e-4, -1e-6
    tau = 4.0
    measured = air + offset + drift * tau
    record = dict(
        air=air[:, None],
        measured=measured[:, None],
        times=np.array([28.0 + tau]),
        pf_start=28.0,
    )
    pre = dict(offset=np.full(55, offset), drift=np.full(55, drift))
    scored = residual_history.score_sample(record, 0, pre)
    assert scored["pre_pulse_corrected_mT"] == pytest.approx(0.0, abs=1e-9)
    assert scored["common_gain"] == pytest.approx(1.0)


def test_the_committed_contract_record_holds():
    record = contract()
    probes = record["probes"]
    assert len(probes) == 55
    assert record["identity_max_abs_mT"] < 1e-6
    rows = [
        dict(anchored=dict(shares=dict(structure=structure, eddy=eddy)))
        for structure, eddy in zip(
            record["anchored_structure_share"], record["anchored_eddy_share"]
        )
    ]
    assert residual_history.summarise(rows, "anchored") == pytest.approx(
        record["summary"]["anchored"]
    )
    assert record["summary"]["anchored"]["probes_structure_majority"] == 55
    assert record["summary"]["anchored"]["probes_eddy_majority"] == 0
    offsets = np.array(record["pre_pulse_offset_mT"])
    drifts = np.array(record["pre_pulse_drift_mT_per_s"])
    assert offsets.size == drifts.size == 55
    bounds = record["pre_pulse"]
    assert offsets.min() == pytest.approx(bounds["offset_mT"]["minimum"])
    assert offsets.max() == pytest.approx(bounds["offset_mT"]["maximum"])
    assert np.median(offsets) == pytest.approx(bounds["offset_mT"]["median"])
    assert drifts.min() == pytest.approx(bounds["drift_mT_per_s"]["minimum"])
    assert drifts.max() == pytest.approx(bounds["drift_mT_per_s"]["maximum"])
    assert np.median(drifts) == pytest.approx(bounds["drift_mT_per_s"]["median"])
    assert record["landed"]["raw_mT"] > record["landed"]["common_mT"]
    assert record["quiet"]["scores"]["raw_mT"] > record["quiet"]["scores"]["common_mT"]


def test_the_driver_uses_the_shared_calibration_helpers():
    text = (HERE / "residual_history.py").read_text()
    assert "measure.affine(" in text
    assert "measure.rmse(" in text
    assert "def affine" not in text
    assert "def rmse" not in text
