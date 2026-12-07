"""The refinement producer judges probes through the owner's one-percent verdict."""

from __future__ import annotations

import numpy as np

from scripts.west_iron_linear import refinement_change
from scripts.west_iron_linear.measure import refinement_verdict

PROBES = [[5.52, 0.0], [6.52, 0.0], [8.52, 0.0]]
REFERENCE = [2.4379e-4, 1.63357e-4, 7.2741e-5]


def receipts(change):
    reference = np.array(REFERENCE)
    candidate = reference * (1.0 + np.asarray(change, dtype=float))
    return (
        {
            "mesh": "graded-16-80",
            "probes_m": PROBES,
            "combined": {"magnitude_T": reference.tolist()},
        },
        {
            "mesh": "graded-8-40",
            "probes_m": PROBES,
            "full_drive": {
                "magnitude_T": candidate.tolist(),
                "converged": True,
                "iterations": 8,
            },
        },
    )


def test_the_producer_completes_inside_the_limit():
    row = refinement_change.refinement_row(*receipts([0.004, -0.003, 0.002]))
    assert row["status"] == "complete"
    assert abs(row["maximum_change"] - 0.004) < 1e-12
    assert row["limit"] == 0.01


def test_the_producer_blocks_past_the_limit():
    row = refinement_change.refinement_row(*receipts([0.004, -0.02, 0.002]))
    assert row["status"] == "blocked"
    assert abs(row["maximum_change"] - 0.02) < 1e-12


def test_the_producer_takes_its_verdict_from_the_owner(monkeypatch):
    assert refinement_change.refinement_verdict is refinement_verdict
    calls = []

    def fake(reference, candidate):
        calls.append((np.asarray(reference), np.asarray(candidate)))
        return {
            "status": "blocked",
            "relative_change": [0.0, 0.0, 0.0],
            "maximum_change": 0.0,
        }

    monkeypatch.setattr(refinement_change, "refinement_verdict", fake)
    row = refinement_change.refinement_row(*receipts([0.001, 0.001, 0.001]))
    assert row["status"] == "blocked"
    assert len(calls) == 1


def test_the_alternate_reference_is_judged_by_the_same_verdict(monkeypatch):
    calls = []

    def fake(reference, candidate):
        calls.append(None)
        if len(calls) == 1:
            return {
                "status": "complete",
                "relative_change": [0.001, 0.001, 0.001],
                "maximum_change": 0.001,
            }
        return {
            "status": "blocked",
            "relative_change": [0.001, 0.02, 0.001],
            "maximum_change": 0.02,
        }

    monkeypatch.setattr(refinement_change, "refinement_verdict", fake)
    reference_row, candidate_row = receipts([0.001, 0.001, 0.001])
    alternate_row = {"cholesky": {"magnitude_T": REFERENCE}}
    try:
        refinement_change.refinement_row(
            reference_row, candidate_row, alternate_row=alternate_row
        )
    except AssertionError as error:
        assert "disagree" in str(error)
    else:
        raise AssertionError("the disagreeing references were accepted")
    assert len(calls) == 2
