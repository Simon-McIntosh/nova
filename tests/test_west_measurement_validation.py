"""Regression cover for the WEST measurement comparison.

Four properties carry the record.  The limb arm is exactly the subtraction it
states, so a change to the arm construction cannot silently re-rank the models.
The common calibration is the air arm's fit applied unchanged, so no iron arm
can tune its own scale against the data.  A receipt that carries the model
values is scoreable whatever phase label the writing job left on it, which is
the guard the offline re-score depends on.  And the limb loop term is the
toroidal average of the field, so a single-azimuth value cannot pass for it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nova.biot.toroidalaverage import average_toroidal_field
from scripts.west_measurement_validation import analyse, measure
from scripts.west_measurement_validation.limbs import LimbModel

PROBE = np.array([1.0, -2.0, 3.0, 0.5])
LOOP = np.array([0.4, -0.3])


def record():
    """Return a minimal receipt in the shape a scored run writes."""
    air = dict(probe_values=PROBE.tolist(), loop_values=LOOP.tolist())
    iron_only = dict(
        probe_values=(0.2 * PROBE).tolist(),
        loop_values=(0.5 * LOOP).tolist(),
        limb_probe_values=(0.7 * PROBE).tolist(),
        limb_loop_values=(0.9 * LOOP).tolist(),
        discrete_probe_values=(0.6 * PROBE).tolist(),
        discrete_loop_values=(0.8 * LOOP).tolist(),
    )
    measured = dict(
        probe_values=(1.1 * PROBE).tolist(), loop_values=(1.1 * LOOP).tolist()
    )
    limbs = dict(cells=180, bricks=4608)
    return dict(
        phase="reading", air=air, iron_only=iron_only, measured=measured, limbs=limbs
    )


def test_the_limb_arm_is_the_subtraction_it_states():
    receipt = record()
    arms, measured = measure.assemble(receipt)
    air = np.array(receipt["air"]["probe_values"])
    iron = np.array(receipt["iron_only"]["probe_values"])
    smeared = np.array(receipt["iron_only"]["limb_probe_values"])
    discrete = np.array(receipt["iron_only"]["discrete_probe_values"])
    assert np.array_equal(arms["iron"]["probe"], air + iron)
    assert np.array_equal(arms["limbs"]["probe"], air + iron - smeared + discrete)
    assert np.array_equal(arms["air"]["probe"], air)
    assert np.array_equal(
        measured["probe"], np.array(receipt["measured"]["probe_values"])
    )
    air_loop = np.array(receipt["air"]["loop_values"])
    iron_loop = np.array(receipt["iron_only"]["loop_values"])
    smeared_loop = np.array(receipt["iron_only"]["limb_loop_values"])
    discrete_loop = np.array(receipt["iron_only"]["discrete_loop_values"])
    assert np.array_equal(
        arms["limbs"]["loop"], air_loop + iron_loop - smeared_loop + discrete_loop
    )


def test_the_common_calibration_is_the_air_arm_fit_applied_unchanged():
    receipt = record()
    measure.score(receipt, permutations=8)
    offset, gain = measure.affine(
        np.array(receipt["air"]["probe_values"]),
        np.array(receipt["measured"]["probe_values"]),
    )
    assert receipt["calibration"]["probe"] == pytest.approx(
        dict(offset=offset, gain=gain)
    )
    comparison = receipt["scores"]["comparison"]["probe"]
    arm = np.array(receipt["air"]["probe_values"])
    target = np.array(receipt["measured"]["probe_values"])
    assert comparison["air"]["common_rms"] == pytest.approx(
        measure.rmse(offset + gain * arm, target)
    )
    assert comparison["iron"]["common_rms"] == pytest.approx(
        measure.rmse(offset + gain * (arm * 1.2), target)
    )


def test_a_scored_receipt_is_scoreable_phase_label_aside(tmp_path):
    receipt = record()
    assert analyse.check_receipt(receipt) is receipt
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    replayed = analyse.check_receipt(json.loads(path.read_text()))
    assert "iron_only" in replayed
    with pytest.raises(SystemExit, match="phase"):
        analyse.check_receipt(dict(phase="reading", air=receipt["air"]))


def test_derangements_return_the_draws_asked_for_without_fixed_points():
    draws = list(measure.derangements(9, 25, seed=3))
    assert len(draws) == 25
    identity = np.arange(9)
    assert all(np.all(draw != identity) for draw in draws)


def test_the_limb_loop_term_is_the_toroidal_average():
    def field(radius, height, azimuth):
        vertical = 1.0 + 0.4 * np.cos(2.0 * azimuth)
        return np.column_stack(
            (np.zeros_like(vertical), np.zeros_like(vertical), vertical)
        )

    model = LimbModel.__new__(LimbModel)
    model.cartesian = field
    grid, vertical = model.averaged_vertical(np.array([2.0]), 0.5, step=0.25, count=16)
    assert np.allclose(grid, np.arange(0.25, 2.0 + 0.125, 0.25))
    assert np.allclose(vertical, 1.0, atol=1e-12)
    owner = average_toroidal_field(
        lambda points: field(
            np.hypot(points[:, 0], points[:, 1]),
            points[:, 2],
            np.arctan2(points[:, 1], points[:, 0]),
        ),
        grid,
        np.full_like(grid, 0.5),
        count=16,
    )
    assert np.allclose(vertical, owner.vertical)
