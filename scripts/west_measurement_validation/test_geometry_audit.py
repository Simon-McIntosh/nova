"""Guard the WEST 57410 probe-geometry audit's stored record.

The audit delivers a receipt beside the evidence fragment, and these tests are
what stays red if the receipt stops meaning what the fragment says it means.
They read the committed receipt rather than reopening the pulse, so the gate
needs no database: each test recomputes a claim from the rows the record
carries, and the negative controls mutate a copy the way the record exists to
make visible.

Two claims have a test of their own because they once drifted from their
measurements: the summary statistics (a mixed percentile convention and a
median that did not match the rows) and the plate coupling (a symmetry
residual read as an uncoupled matrix).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from scripts.west_measurement_validation import geometry_figure

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = (
    ROOT
    / "docs"
    / "figures"
    / "iron-core-magnetisation"
    / "icm-west-probe-geometry-audit"
    / "receipt.json"
)
FRAGMENT = (
    ROOT
    / "docs"
    / "evidence"
    / "fragments"
    / "iron-core-magnetisation"
    / "icm-west-probe-geometry-audit.html"
)


def stored():
    return json.loads(RECEIPT.read_text())


def residuals(record):
    return np.array([row["residual_mT"] for row in record["probes"]], dtype=float)


def shifts(record):
    return np.array([row["shift_mm"] for row in record["probes"]], dtype=float)


def coupling_is_consistent(pairs):
    return all(
        np.isclose(
            pair["coupling_coefficient"],
            pair["mutual_uH"] / np.sqrt(pair["self_first_uH"] * pair["self_second_uH"]),
        )
        for pair in pairs
    )


def deviations(record):
    """Return ``{check: holds}`` for every claim the record makes."""
    rows = record["probes"]
    summary = record["summary"]
    conclusion = record["conclusion"]
    inputs = conclusion["inputs"]
    residual = residuals(record)
    shift = shifts(record)
    rotation = np.abs([row["rotation_deg"] for row in rows])
    pairs = record["timing"]["eddy"]["mutual_inductance_pairs"]
    divertor_derived = (
        inputs["source_coil_shift_mm"] == 0.0
        and inputs["source_turn_difference"] == 0
        and inputs["divertor_shift_mm"] > inputs["plausible_shift_mm"]
    )
    correction_derived = (
        inputs["array_shift_mm"] <= inputs["plausible_shift_mm"]
        and abs(inputs["array_rotation_deg"]) <= inputs["plausible_rotation_deg"]
    )
    return {
        "rms_matches_rows": np.isclose(
            summary["rms_mT"], np.sqrt(np.mean(residual**2))
        ),
        "median_residual_matches_rows": np.isclose(
            summary["median_residual_mT"], np.median(residual)
        ),
        "quartiles_match_rows": np.allclose(
            [summary["shift_q25_mm"], summary["shift_q75_mm"]],
            [np.percentile(shift, 25), np.percentile(shift, 75)],
        ),
        "shift_extremes_match_rows": np.isclose(summary["max_shift_mm"], shift.max())
        and np.isclose(summary["median_shift_mm"], np.median(shift)),
        "rotation_matches_rows": np.isclose(
            summary["max_abs_rotation_deg"], rotation.max()
        ),
        "probe_count_matches_rows": inputs["probe_count"] == len(rows),
        "probe_ruling_derived": conclusion["probe_geometry_ruled_out"]
        == (inputs["probes_within_plausible_shift"] < len(rows) / 2),
        "divertor_ruling_derived": conclusion["divertor_coil_geometry_ruled_out"]
        == divertor_derived,
        "correction_ruling_derived": conclusion["correction_found"]
        == correction_derived,
        "every_probe_is_drawn": float(shift.min())
        > geometry_figure.SHIFT_AXIS_FLOOR_MM,
        "sub_five_mm_count": int((shift <= summary["plausible_shift_mm"]).sum())
        == summary["probes_within_plausible_shift"],
        "coupling_is_recorded_as_magnitude": len(pairs) == 3
        and coupling_is_consistent(pairs)
        and max(pair["coupling_coefficient"] for pair in pairs) > 0.5,
    }


def test_every_declared_claim_holds_in_the_stored_record():
    failed = [name for name, holds in deviations(stored()).items() if not holds]
    assert failed == []


def test_a_statistic_that_does_not_match_its_rows_reddens():
    record = copy.deepcopy(stored())
    record["summary"]["median_residual_mT"] = 2.9180
    assert not deviations(record)["median_residual_matches_rows"]


def test_a_mixed_quartile_convention_reddens():
    record = copy.deepcopy(stored())
    record["summary"]["shift_q75_mm"] = 264.5
    assert not deviations(record)["quartiles_match_rows"]


def test_a_ruling_that_is_not_derived_reddens():
    record = copy.deepcopy(stored())
    record["conclusion"]["correction_found"] = True
    assert not deviations(record)["correction_ruling_derived"]


def test_a_probe_below_the_panel_floor_reddens():
    record = copy.deepcopy(stored())
    record["probes"][0]["shift_mm"] = geometry_figure.SHIFT_AXIS_FLOOR_MM / 2.0
    assert not deviations(record)["every_probe_is_drawn"]


def test_a_zeroed_coupling_reddens():
    record = copy.deepcopy(stored())
    for pair in record["timing"]["eddy"]["mutual_inductance_pairs"]:
        pair["coupling_coefficient"] = 0.0
    assert not deviations(record)["coupling_is_recorded_as_magnitude"]


def test_the_fragment_quotes_the_stored_statistics():
    summary = stored()["summary"]
    text = FRAGMENT.read_text()
    assert "median %.4f mT" % summary["median_residual_mT"] in text
    assert (
        "%.1f / %.1f / %.1f mm"
        % (
            summary["shift_q25_mm"],
            summary["median_shift_mm"],
            summary["shift_q75_mm"],
        )
        in text
    )
    assert "2.9180" not in text
    assert "no measurable mutual" not in text


def test_the_fragment_quotes_the_strongest_plate_coupling():
    pairs = stored()["timing"]["eddy"]["mutual_inductance_pairs"]
    strongest = max(pairs, key=lambda pair: pair["coupling_coefficient"])
    text = FRAGMENT.read_text()
    assert "%.2f" % strongest["mutual_uH"] in text
    assert "%.2f" % strongest["coupling_coefficient"] in text


def test_the_drivers_use_the_shared_helpers():
    here = Path(__file__).resolve().parent
    audit = (here / "geometry_audit.py").read_text()
    assert "measure.save(" in audit
    assert "def save(" not in audit
    assert "measure.project(" in audit
    assert "def project(" not in audit
    figure = (here / "geometry_figure.py").read_text()
    assert "wall_unit_from_ids" in figure
    assert "set_axis_off()" in figure
    assert "bbox_to_anchor=(0.0, 1.02)" in figure
    assert "SHIFT_AXIS_FLOOR_MM" in figure
