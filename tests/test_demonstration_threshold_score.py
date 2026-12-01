"""Fail-closed tests for the fixed-cohort demonstration scorer."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from benchmarks.demonstration_threshold_score import (
    EXPECTED_DIIID_ROWS,
    EXPECTED_MAST_ARMS,
    ScoreRefusal,
    _reference_geometry_reading,
    run,
    score_payloads,
)
from nova.imas.mast_efit_referee import EfitReferee, compare_reference_geometry
from nova.imas.mast_parity_chain import TopologyLabels

BASE_BOUNDARY = np.array(
    [[0.8, -0.2], [1.2, -0.2], [1.2, 0.2], [0.8, 0.2]], dtype=float
)
BASE_X_POINT = np.array([1.0, -0.2], dtype=float)


def _mast_row(
    shot: int,
    slice_index: int,
    arm: str,
    *,
    agrees: bool | None,
    boundary_offset: float = 0.01,
    saddle_offset: float = 0.02,
    closed: bool = True,
) -> dict:
    """Build one MAST bank row whose geometry drives the referee-routed reads."""

    boundary = BASE_BOUNDARY + np.array([boundary_offset, 0.0])
    return {
        "identity": f"{shot}/{slice_index}",
        "shot": shot,
        "slice_index": slice_index,
        "arm": arm,
        "time_s": 0.2,
        "converged": True,
        "terminal_residual": 1e-9,
        "efit_label": "diverted",
        "nova_achieved_class": "diverted",
        "label_agreement": agrees,
        "comparison_failures": [],
        "nova_axis_m": [1.0, 0.0],
        "efit_axis_m": [1.0, 0.0],
        "nova_closed_boundary_m": boundary.tolist() if closed else None,
        "efit_lcfs_m": BASE_BOUNDARY.tolist(),
        "nova_selected_saddle_m": (
            None
            if saddle_offset is None
            else (BASE_X_POINT + np.array([0.0, saddle_offset])).tolist()
        ),
        "efit_x_points_m": [BASE_X_POINT.tolist(), [1.0, 0.2]],
    }


def _mast_bank() -> dict:
    rows = [
        _mast_row(shot, slice_index, arm, agrees=index < 7)
        for index, (shot, slice_index, arm) in enumerate(EXPECTED_MAST_ARMS)
    ]
    return {"rows": rows}


def _diiid_bank() -> dict:
    return {
        "result": {
            "frame_records": [
                {
                    "shot": shot,
                    "frame": frame,
                    "finite": True,
                    "converged": True,
                    "fixed_point_relative_residual": 3e-8,
                    "metrics": {
                        "topology_class_agreement": True,
                        "boundary_comparison_failures": [],
                        "closed_boundary_symmetric_rms_distance_m": 0.3,
                        "polished_saddle_to_nearest_efit_x_m": 0.025,
                    },
                }
                for shot, frame in EXPECTED_DIIID_ROWS
            ]
        }
    }


def _expected_reference_reading(row: dict) -> tuple[float | None, float | None]:
    """Reproduce the distance read with the referee's own comparison directly."""

    closed = np.asarray(row["nova_closed_boundary_m"], dtype=float)
    reference_lcfs = np.asarray(row["efit_lcfs_m"], dtype=float)
    x_points = np.asarray(row["efit_x_points_m"], dtype=float)
    topology = TopologyLabels(
        magnetic_axis_m=np.asarray([row["nova_axis_m"]], dtype=float),
        x_point_m=np.asarray([row["nova_selected_saddle_m"]], dtype=float),
        lcfs_m=closed[None, :, :],
        diverted=np.array([row["nova_achieved_class"] == "diverted"]),
        core_mask=np.zeros((1, 0), dtype=bool),
        common_scrape_off_mask=np.zeros((1, 0), dtype=bool),
        private_flux_mask=np.zeros((1, 0), dtype=bool),
        excluded_material_mask=np.zeros((1, 0), dtype=bool),
    )
    referee = EfitReferee(
        shot=int(row["shot"]),
        time_s=np.array([row["time_s"]]),
        magnetic_axis_m=np.asarray([row["efit_axis_m"]], dtype=float),
        lcfs_m=reference_lcfs[None, :, :],
        x_points_m=x_points[None, :, :],
        diverted=np.array([row["efit_label"] == "diverted"]),
        usable=np.array([True]),
    )
    scores = compare_reference_geometry(np.array([row["time_s"]]), topology, referee)
    return scores.lcfs_distance_m[0], scores.x_point_distance_m[0]


def test_every_row_receipt_carries_its_converged_flag_and_terminal_residual():
    mast = _mast_bank()
    mast["rows"][0]["converged"] = False
    mast["rows"][0]["terminal_residual"] = 2.4e-4
    diiid = _diiid_bank()
    diiid["result"]["frame_records"][1]["converged"] = False
    diiid["result"]["frame_records"][1]["fixed_point_relative_residual"] = 4.3e-4

    result = score_payloads(mast, diiid)

    assert result["mast"]["rows"][0]["converged"] is False
    assert result["mast"]["rows"][0]["terminal_residual"] == pytest.approx(2.4e-4)
    assert result["diiid"]["rows"][1]["converged"] is False
    assert result["diiid"]["rows"][1]["terminal_residual"] == pytest.approx(4.3e-4)
    assert result["diiid"]["rows"][0]["terminal_residual"] == pytest.approx(3e-8)


def test_synthetic_complete_banks_pass_all_three_gates():
    result = score_payloads(_mast_bank(), _diiid_bank())

    assert result["verdict"] == "PASS"
    assert result["gates"]["mast_class_agreement"]["measured"] == {
        "agreement_count": 7,
        "declared_denominator": 12,
    }
    assert (
        result["gates"]["declared_row_saddle_distance"]["measured"][
            "declared_denominator"
        ]
        == 17
    )
    assert all(gate["passes"] for gate in result["gates"].values())
    assert all("threshold" in gate for gate in result["gates"].values())
    assert all("contributing_rows" in gate for gate in result["gates"].values())
    assert all("excluded_rows" in gate for gate in result["gates"].values())


def test_scorer_reads_one_stored_row_exactly_as_the_referee_does():
    row = _mast_bank()["rows"][2]

    lcfs, saddle, failures = _reference_geometry_reading(row)
    expected_lcfs, expected_saddle = _expected_reference_reading(row)

    assert failures == []
    assert lcfs == pytest.approx(expected_lcfs, rel=1e-12, abs=1e-12)
    assert saddle == pytest.approx(expected_saddle, rel=1e-12, abs=1e-12)


def test_mast_class_agreement_is_the_comparators_typed_value_not_rederived():
    row = _mast_bank()["rows"][0]
    row["nova_achieved_class"] = "limited"
    row["efit_label"] = "diverted"
    row["label_agreement"] = True

    result = score_payloads({"rows": [row, *_mast_bank()["rows"][1:]]}, _diiid_bank())

    assert result["mast"]["rows"][0]["class_agreement"] is True
    assert result["gates"]["mast_class_agreement"]["measured"]["agreement_count"] == 7


def test_diiid_class_agreement_is_the_comparators_typed_value():
    diiid = _diiid_bank()
    diiid["result"]["frame_records"][0]["metrics"]["topology_class_agreement"] = False

    result = score_payloads(_mast_bank(), diiid)

    assert result["diiid"]["rows"][0]["class_agreement"] is False


def test_a_complete_bank_can_fail_a_locked_threshold_without_refusal():
    mast = _mast_bank()
    mast["rows"][6] = _mast_row(
        *EXPECTED_MAST_ARMS[6], agrees=True, boundary_offset=1.0
    )

    result = score_payloads(mast, _diiid_bank())

    assert result["verdict"] == "FAIL"
    assert not result["gates"]["closed_boundary_symmetric_rms"]["passes"]


def test_missing_mast_identity_is_refused():
    mast = _mast_bank()
    mast["rows"].pop()

    with pytest.raises(ScoreRefusal, match="cohort mismatch"):
        score_payloads(mast, _diiid_bank())


def test_duplicate_mast_identity_is_refused():
    mast = _mast_bank()
    mast["rows"][-1] = copy.deepcopy(mast["rows"][0])

    with pytest.raises(ScoreRefusal, match="duplicate identities"):
        score_payloads(mast, _diiid_bank())


def test_substituted_diiid_identity_is_refused():
    diiid = _diiid_bank()
    diiid["result"]["frame_records"][0]["frame"] = 180

    with pytest.raises(ScoreRefusal, match="substituted"):
        score_payloads(_mast_bank(), diiid)


def test_null_class_agreement_counts_against_fixed_denominator():
    mast = _mast_bank()
    mast["rows"][0]["label_agreement"] = None

    result = score_payloads(mast, _diiid_bank())
    gate = result["gates"]["mast_class_agreement"]

    assert result["verdict"] == "FAIL"
    assert gate["measured"] == {"agreement_count": 6, "declared_denominator": 12}
    assert gate["contributing_rows"][0]["reason"] == "class_agreement_unavailable"
    assert gate["contributing_rows"][0]["value"] is None


def test_absent_closed_boundary_is_excluded_without_shrinking_denominator():
    mast = _mast_bank()
    mast["rows"][0]["nova_closed_boundary_m"] = None

    result = score_payloads(mast, _diiid_bank())
    gate = result["gates"]["closed_boundary_symmetric_rms"]

    assert result["verdict"] == "FAIL"
    assert gate["measured"]["declared_denominator"] == 17
    assert gate["measured"]["eligible_row_count"] == 11
    assert gate["excluded_rows"][0]["identity"] == {
        "machine": "MAST",
        "shot": EXPECTED_MAST_ARMS[0][0],
        "slice_index": EXPECTED_MAST_ARMS[0][1],
        "arm": EXPECTED_MAST_ARMS[0][2],
    }
    assert "closed_boundary_rms_unavailable" in gate["excluded_rows"][0]["reason"]
    assert (
        "comparison_operand_failure:missing_predicted_closed_boundary"
        in gate["excluded_rows"][0]["reason"]
    )


def test_nonconverged_row_is_rms_ineligible_without_refusal():
    mast = _mast_bank()
    mast["rows"][0]["converged"] = False

    result = score_payloads(mast, _diiid_bank())
    gate = result["gates"]["closed_boundary_symmetric_rms"]

    assert result["verdict"] == "FAIL"
    assert gate["measured"]["declared_denominator"] == 17
    assert gate["excluded_rows"][0]["reason"].startswith("non_converged")


def test_absent_saddle_fails_gate_and_names_declared_row():
    mast = _mast_bank()
    mast["rows"][3] = _mast_row(
        *EXPECTED_MAST_ARMS[3], agrees=False, saddle_offset=None
    )

    result = score_payloads(mast, _diiid_bank())
    gate = result["gates"]["declared_row_saddle_distance"]

    assert result["verdict"] == "FAIL"
    assert gate["measured"]["declared_denominator"] == 17
    assert gate["excluded_rows"][0]["identity"] == {
        "machine": "MAST",
        "shot": EXPECTED_MAST_ARMS[3][0],
        "slice_index": EXPECTED_MAST_ARMS[3][1],
        "arm": EXPECTED_MAST_ARMS[3][2],
    }
    assert gate["excluded_rows"][0]["reason"] == "saddle_distance_unavailable"


def test_null_saddle_on_declared_diiid_row_fails_gate():
    diiid = _diiid_bank()
    diiid["result"]["frame_records"][3]["metrics"][
        "polished_saddle_to_nearest_efit_x_m"
    ] = None

    result = score_payloads(_mast_bank(), diiid)
    gate = result["gates"]["declared_row_saddle_distance"]

    assert result["verdict"] == "FAIL"
    assert gate["measured"]["declared_denominator"] == 17
    assert gate["excluded_rows"][0]["identity"] == {
        "machine": "DIII-D",
        "shot": EXPECTED_DIIID_ROWS[3][0],
        "frame": EXPECTED_DIIID_ROWS[3][1],
    }
    assert gate["excluded_rows"][0]["reason"] == "saddle_distance_unavailable"


def test_empty_bank_is_refused():
    with pytest.raises(ScoreRefusal, match="bank is empty"):
        score_payloads({"rows": []}, _diiid_bank())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_diiid_metric_fails_saddle_gate(value):
    diiid = _diiid_bank()
    diiid["result"]["frame_records"][2]["metrics"][
        "polished_saddle_to_nearest_efit_x_m"
    ] = value

    result = score_payloads(_mast_bank(), diiid)

    assert result["verdict"] == "FAIL"
    assert (
        result["gates"]["declared_row_saddle_distance"]["excluded_rows"][0]["reason"]
        == "saddle_distance_unavailable"
    )


def test_run_writes_strict_json_with_input_digests_and_fail_verdict(tmp_path):
    mast = _mast_bank()
    mast["rows"][0] = _mast_row(*EXPECTED_MAST_ARMS[0], agrees=True, saddle_offset=0.05)
    mast_path = tmp_path / "mast.json"
    diiid_path = tmp_path / "diiid.json"
    output = tmp_path / "receipt.json"
    mast_path.write_text(json.dumps(mast))
    diiid_path.write_text(json.dumps(_diiid_bank()))

    receipt = run(mast_path, diiid_path, output)
    decoded = json.loads(
        output.read_text(), parse_constant=lambda value: pytest.fail(value)
    )

    assert receipt["verdict"] == "FAIL"
    assert decoded == receipt
    assert len(receipt["inputs"]["mast"]["sha256"]) == 64
    assert len(receipt["inputs"]["diiid"]["sha256"]) == 64
    assert len(receipt["inputs"]["mast"]["declared_identities"]) == 12
    assert len(receipt["inputs"]["diiid"]["declared_identities"]) == 5
