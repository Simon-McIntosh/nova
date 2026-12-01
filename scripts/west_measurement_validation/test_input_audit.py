"""Guard the WEST 57410 input audit's contracts and its stored record.

The audit reports a comparison as a number.  These tests are what stays red if
the comparison stops meaning what the fragment says it means: each one breaks a
copy of the stored record in the way the contract exists to catch, and each one
checks the record still carries the measurements the fragment and the landing
quote.

They read the committed receipt rather than reopening the pulse, so the gate
needs no database and no GPU.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from scripts.west_measurement_validation import contracts

EVIDENCE = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "evidence"
    / "fragments"
    / "iron-core-magnetisation"
    / "icm-west-input-audit"
)


def stored(name="input-audit.json"):
    return json.loads((EVIDENCE / name).read_text())


def test_every_contract_holds_in_the_stored_record():
    record = stored()
    expectations = record["contracts"]
    assert expectations
    assert set(expectations) == set(contracts.evaluate(record))
    failed = [name for name, holds in expectations.items() if not holds]
    assert failed == []


def test_a_changed_current_reddens_the_archive_comparison():
    record = copy.deepcopy(stored())
    record["coil_summary"]["max_current_difference_A"] = 0.5
    assert contracts.evaluate(record)["currents_agree_with_the_archive"] is False
    with pytest.raises(
        contracts.AuditContractError, match="currents_agree_with_the_archive"
    ):
        contracts.require(record)


def test_a_flipped_loop_sign_reddens_the_archive_comparison():
    record = copy.deepcopy(stored())
    record["magnetics"]["loop_ratio_min"] = 1.0
    assert contracts.evaluate(record)["loops_are_inverted_against_the_archive"] is False


def test_a_turns_mismatch_reddens_the_census_comparison():
    record = copy.deepcopy(stored())
    record["coil_summary"]["turns_mismatch_with_census"] = ["A"]
    assert contracts.evaluate(record)["turns_agree_with_the_census"] is False


def test_a_restored_extent_that_helped_would_redden_the_fit_comparison():
    record = copy.deepcopy(stored())
    record["attribution"]["extent"]["restored"]["after_gain"] = 0.001
    assert contracts.evaluate(record)["restored_extents_worsen_the_fit"] is False


def test_the_stored_record_carries_the_single_coil_flip_study():
    record = stored()
    flips = record["attribution"]["flips"]
    assert flips["count"] == 17
    assert len(flips["rows"]) == 17
    assert {row["name"] for row in flips["rows"]} == {
        row["name"] for row in record["coils"]
    }
    assert flips["better_count"] + flips["worse_count"] == 17


def test_the_stored_record_carries_the_extent_and_half_split():
    attribution = stored()["attribution"]
    extent = attribution["extent"]
    assert extent["restored"]["after_gain"] > extent["as_built"]["after_gain"]
    assert (
        attribution["halves"]["upper_count"] + attribution["halves"]["lower_count"]
        == 55
    )
    assert attribution["central_solenoid"]["probes_over_half"] == 53
    assert attribution["divertor"]["count"] == 18


def test_the_numbers_the_fragment_quotes_are_the_stored_ones():
    attribution = stored()["attribution"]
    extent = attribution["extent"]
    assert extent["as_built"]["after_gain"] == pytest.approx(0.009064577902798883)
    assert extent["restored"]["after_gain"] == pytest.approx(0.010137343621466205)
    assert attribution["halves"]["upper_rms_T"] == pytest.approx(0.010941590784894886)
    assert attribution["halves"]["lower_rms_T"] == pytest.approx(0.015171417050594894)
    assert attribution["flips"]["rows"][0]["as_built"] == pytest.approx(
        0.012440735400015335
    )
    assert attribution["central_solenoid"]["over_half_field_max_mT"] == pytest.approx(
        70.6084727562733
    )


def test_the_drivers_use_the_shared_helpers():
    here = Path(__file__).resolve().parent
    material = (here / "material_sensitivity.py").read_text()
    assert "measure.save(" in material
    assert ".pending" not in material
    figure = (here / "probe_figure.py").read_text()
    assert "from nova.media.ink import" in figure
    assert 'spines["top"].set_visible(False)' not in figure
    audit = (here / "input_audit.py").read_text()
    assert "measure.affine(" in audit
    assert "def free_fit" not in audit
