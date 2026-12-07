"""Pin the loop-flux referee's functional, its mirror detector and its frames.

Three things have to be right before any number in the receipt means anything:

* the closed-polyline functional reproduces the reference implementation's
  worked cases, so a multi-position loop's flux is the angle-weighted ``psi``
  difference rather than the flux at one of its ends;
* a loop set whose signs are all flipped measures a scale of -1, so the
  detector really fires on a mirrored set;
* the committed receipt's copy-to-copy relations are exact and its COCOS frames
  follow from them, since the whole verdict rests on those relations.

The last test re-measures the two cheapest copies from their data files and
compares them with the committed receipt, so a silent change in the reader or
the coil model is caught rather than frozen into a stale JSON file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.flux_loop_sign_referee import referee

RECEIPT = Path("scripts/flux_loop_sign_referee/receipt.json")


def loop(positions):
    return dict(positions=positions)


def test_single_position_loop_is_the_flux_at_that_point():
    value = referee.assemble([loop([(4.0, 2.0, 0.0)])], np.array([6.0]))
    assert value[0] == pytest.approx(6.0)


def test_toroidal_quarter_arcs_weight_by_angle():
    # The reference implementation's worked case: four vertices spanning a
    # quarter turn each, psi(r, z) = r, expected -0.25.
    vertices = [
        (4.0, 0.0, 0.0),
        (4.0, 0.0, np.pi / 2),
        (5.0, 0.0, np.pi / 2),
        (5.0, 0.0, 0.0),
    ]
    values = np.array([4.0, 4.0, 5.0, 5.0])
    assert referee.assemble([loop(vertices)], values)[0] == pytest.approx(-0.25)


def test_closing_edge_contributes():
    # The second worked case: the closing edge carries a quarter turn, and the
    # expected total is -0.125.
    vertices = [
        (4.0, 0.0, 0.0),
        (4.0, 0.0, np.pi / 2),
        (5.0, 0.0, np.pi / 2),
        (5.0, 0.0, np.pi / 4),
    ]
    values = np.array([4.0, 4.0, 5.0, 5.0])
    assert referee.assemble([loop(vertices)], values)[0] == pytest.approx(-0.125)


def test_a_planted_mirror_measures_minus_one():
    prediction = np.array([1.0, -2.0, 3.5, 0.5, -4.0, 2.25])
    agreeing = referee.metrics(prediction, prediction)
    assert agreeing["scale_through_origin"] == pytest.approx(1.0)
    assert agreeing["correlation"] == pytest.approx(1.0)
    flipped = referee.metrics(prediction, -prediction)
    assert flipped["scale_through_origin"] == pytest.approx(-1.0)
    assert flipped["correlation"] == pytest.approx(-1.0)
    assert flipped["sign_agreement"] == 0.0


def receipt():
    return json.loads(RECEIPT.read_text())


def test_every_copy_carries_its_dd_version_cocos_and_hashes():
    for record in receipt()["copies"]:
        assert record["dd_version"]
        assert record["cocos_container"] == referee.cocos_of_container(
            record["dd_version"]
        )
        assert record["hashes"]
        assert len(record["hashes"]) >= 3
        assert record["loop_count"] == len(record["vectors"]["stored"])


def test_copy_relations_are_exact_and_frames_follow():
    data = receipt()
    for machine, pairs in data["cross_check"].items():
        for name, values in pairs.items():
            assert values["ratio_of_means"] == pytest.approx(1.0, abs=1e-9) or (
                values["ratio_of_means"] == pytest.approx(-1.0, abs=1e-9)
            )
            smallest = (
                values["max_absolute_sum"]
                if values["ratio_of_means"] < 0
                else values["max_absolute_difference"]
            )
            assert smallest < 1e-9
    frames = {
        record["frame"]["label"]: record["frame"]["implied_values_cocos"]
        for record in data["copies"]
    }
    assert frames == {
        "WEST:curated": 17,
        "WEST:dd3": 11,
        "ITER:curated": 11,
        "AUG:source": 11,
        "AUG:dd3": 17,
        "AUG:curated": 11,
        "TCV:source": 17,
        "TCV:curated": 11,
    }
    matching = {
        record["frame"]["label"]: record["frame"]["values_match_container"]
        for record in data["copies"]
    }
    assert matching["WEST:curated"] is True
    for label in ("ITER:curated", "AUG:curated", "TCV:curated"):
        assert matching[label] is False


def test_copy_relations_hold_across_the_shared_range():
    """One sign step separates a machine's copies, not a rescaling.

    The relation is exact where both copies are sampled and carries a small
    resampling residue where one of them is not, so the bound is absolute rather
    than at the float32 floor; the measured-sample check above is the exact one.
    """
    sweep = receipt()["relation_sweep"]
    assert set(sweep) == {"WEST", "AUG", "TCV"}
    for machine, block in sweep.items():
        low, high = block["shared_range_s"]
        assert high > low
        for name, values in block["pairs"].items():
            assert len(values["times_s"]) >= 5
            smallest = min(
                values["max_absolute_sum"], values["max_absolute_difference"]
            )
            assert smallest < 0.1, (machine, name, values)


def test_delivered_copies_split_west_from_the_rest():
    data = receipt()
    measured = {
        record["frame"]["label"]: record["metrics"]["total"]["scale_through_origin"]
        for record in data["copies"]
        if record["role"] == "curated"
    }
    assert measured["WEST:curated"] > 0.5
    for label in ("ITER:curated", "AUG:curated", "TCV:curated"):
        assert measured[label] < -0.3


def test_coil_prediction_does_not_inherit_the_copy_sign():
    """The same pulse's DD 3 and DD 4 copies give the same coil flux."""
    receipt_data = {record["frame"]["label"]: record for record in receipt()["copies"]}
    west, west_dd3 = receipt_data["WEST:curated"], receipt_data["WEST:dd3"]
    predicted = np.array(west["vectors"]["coil"])
    predicted_dd3 = np.array(west_dd3["vectors"]["coil"])
    assert np.abs(predicted - predicted_dd3).max() < 1e-9
    stored = np.array(west["vectors"]["stored"])
    stored_dd3 = np.array(west_dd3["vectors"]["stored"])
    assert np.abs(stored + stored_dd3).max() < 1e-9


def test_remeasured_copies_match_the_receipt():
    data = {record["frame"]["label"]: record for record in receipt()["copies"]}
    aug_source = next(
        item
        for item in referee.COPIES
        if item["role"] == "source" and item["machine"] == "AUG"
    )
    for label, copy, fallback in (
        ("WEST:curated", referee.COPIES[0], None),
        ("AUG:source", aug_source, data["AUG:curated"]["slice"]["time_s"]),
    ):
        measured = referee.measure(copy, fallback_time=fallback)
        expected = data[label]["metrics"]["coil"]["scale_through_origin"]
        assert measured["metrics"]["coil"]["scale_through_origin"] == pytest.approx(
            expected, abs=1e-9
        )
        assert measured["slice"]["time_s"] == pytest.approx(
            data[label]["slice"]["time_s"], abs=1e-12
        )
