"""Check the recorded stall-trace product against the method that made it.

The measurement itself runs for hours, so its product is read back here rather
than re-solved: the recorded per-promotion trajectory must reproduce the tail
contraction and terminal residual the report states, the August series must
reproduce the contraction the stall report quotes, and the projection must put
the head arm outside the production promotion budget.  These are the checks
that decide whether the record and the method agree, and they run in seconds
because they read numbers instead of solving.

Run from the repository root with the shared environment interpreter; the
recorded report and the reconciliation are named by environment variables so a
run reads the file it actually produced.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from contraction import tail_contraction
from replay_august_tail import (
    AUGUST_SERIES,
    REPORTED_PROMOTIONS_TO_CRITERION,
    REPORTED_Q,
)

RUN_DIR = Path(
    os.environ.get(
        "STALL_TRACE_RUN_DIR",
        "/home/ITER/mcintos/.config/reckon/crew/runs/"
        "r-20261129T130740389487-ebd-stall-trace-at-head",
    )
)
HEAD_REPORT = RUN_DIR / "stride-33-promotions12.json"
RECONCILIATION = RUN_DIR / "reconciliation.json"
PRODUCTION_BUDGET = 12
CRITERION = 1.0e-8


def _report() -> dict:
    return json.loads(HEAD_REPORT.read_text())


@pytest.fixture(scope="module")
def head() -> dict:
    if not HEAD_REPORT.exists():
        pytest.skip(f"no recorded head report at {HEAD_REPORT}")
    return _report()


def test_august_series_reproduces_the_reported_contraction() -> None:
    measured = tail_contraction(AUGUST_SERIES, 9)
    assert measured == pytest.approx(REPORTED_Q, abs=5.0e-4)


def test_august_series_reproduces_the_reported_budget() -> None:
    projected = math.log(CRITERION / AUGUST_SERIES[-1]) / math.log(
        tail_contraction(AUGUST_SERIES, 9)
    )
    assert projected == pytest.approx(REPORTED_PROMOTIONS_TO_CRITERION, abs=10.0)


def test_recorded_trajectory_reproduces_its_own_contraction(head: dict) -> None:
    trajectory = head["promotion_trajectory"]
    assert tail_contraction(trajectory, 9) == pytest.approx(
        head["q_tail_nine"], abs=1.0e-12
    )
    assert trajectory[-1] == pytest.approx(head["terminal_residual"], abs=1.0e-15)


def test_head_arm_does_not_reach_the_criterion_inside_the_budget(head: dict) -> None:
    assert head["promotion_budget"] <= PRODUCTION_BUDGET
    assert head["terminal_residual"] > CRITERION
    assert head["reached_criterion_in_production_budget"] is False


def test_reconciliation_passes_and_projects_past_the_budget() -> None:
    if not RECONCILIATION.exists():
        pytest.skip(f"no recorded reconciliation at {RECONCILIATION}")
    summary = json.loads(RECONCILIATION.read_text())
    assert summary["all_checks_pass"] is True
    (row,) = summary["rows"]
    assert row["projected_promotions_to_criterion"] > PRODUCTION_BUDGET
    assert row["reached_criterion"] is False