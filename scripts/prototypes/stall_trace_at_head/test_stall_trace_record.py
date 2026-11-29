"""Check the stall-trace method and the recorded product it produced.

The measurement itself runs for hours, so two things are checked here instead.
The *method* is exercised on synthetic inputs: the driver's promotion capture
must turn a solver result into the trajectory it claims, the projection must
invert the exponential fit, and the figure must read the one August series the
negative control also reads.  Those run in any checkout and redden when the
capture, the projection or the series' single owner regresses.

The *product* is checked against the run directory the measurement wrote: the
recorded trajectory must reproduce its own contraction and terminal residual,
and the head arm must not reach the criterion inside its promotions.  Those
read a file outside the repository and are skipped when it is absent, so a
fresh checkout runs the method checks and cannot go green while the method is
broken.

Run from the repository root with the shared environment interpreter.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import plot_trace
import replay_august_tail
from contraction import projected_promotions, tail_contraction
from measure_trace import _promotion_residuals, _trajectory_record

RUN_DIR = Path(
    os.environ.get(
        "STALL_TRACE_RUN_DIR",
        "/home/ITER/mcintos/.config/reckon/crew/runs/"
        "r-20261129T130740389487-ebd-stall-trace-at-head",
    )
)
HEAD_REPORT = RUN_DIR / "stride-33-promotions12.json"
RECONCILIATION = RUN_DIR / "reconciliation.json"
FRAGMENT = (
    Path(__file__).resolve().parents[3]
    / "docs"
    / "evidence"
    / "fragments"
    / "efit-baseline-demonstration"
    / "ebd-stall-trace-at-head.html"
)
CRITERION = 1.0e-8


def _solver_result(before: list[float], after: list[float], attempted: int):
    """A stand-in for the fixed-point result the driver reads its trace from."""
    return SimpleNamespace(
        inner_iteration_residuals_before=np.asarray(before, dtype=np.float64),
        inner_iteration_residuals_after=np.asarray(after, dtype=np.float64),
        attempted_newton_promotions=np.asarray(attempted),
    )


@pytest.fixture(scope="module")
def head() -> dict:
    if not HEAD_REPORT.exists():
        pytest.skip(f"no recorded head report at {HEAD_REPORT}")
    return json.loads(HEAD_REPORT.read_text())


def test_capture_keeps_the_entry_residual_and_every_finite_outcome() -> None:
    result = _solver_result(
        before=[1.0e-3, 9.0e-4, 8.0e-4],
        after=[9.0e-4, 8.0e-4, 7.0e-4],
        attempted=3,
    )
    assert _promotion_residuals(result)["promotion_trajectory"] == [
        1.0e-3,
        9.0e-4,
        8.0e-4,
        7.0e-4,
    ]


def test_capture_drops_padding_and_non_finite_outcomes() -> None:
    result = _solver_result(
        before=[2.0e-3, 1.0e-3, 5.0e-4, 9.9e-1],
        after=[1.0e-3, np.nan, 5.0e-4, np.inf],
        attempted=2,
    )
    assert _promotion_residuals(result)["promotion_trajectory"] == [2.0e-3, 1.0e-3]


def test_capture_trims_to_the_attempted_promotion_count() -> None:
    result = _solver_result(
        before=[4.0e-3, 2.0e-3, 1.0e-3],
        after=[2.0e-3, 1.0e-3, 5.0e-4],
        attempted=1,
    )
    assert _promotion_residuals(result)["promotion_trajectory"] == [4.0e-3, 2.0e-3]


def test_projection_inverts_the_contraction_it_was_fitted_to() -> None:
    terminal, q = 3.432e-4, 0.98624
    promotions = projected_promotions(terminal, q)
    assert promotions == pytest.approx(754.0, abs=1.0)
    assert terminal * q**promotions == pytest.approx(CRITERION, rel=1.0e-9)


def test_projection_counts_from_the_terminal_not_the_run_start() -> None:
    # The projection is the promotions still ahead of the terminal residual, so
    # it composes with the terminal and not with the promotions already spent.
    # Reading it as a total and subtracting an attempted count understates the
    # budget by exactly the promotions already run.
    terminal, q, attempted = 3.431881076452265e-4, 0.9862442633700164, 192
    remaining = projected_promotions(terminal, q)
    assert terminal * q**remaining == pytest.approx(CRITERION, rel=1.0e-9)
    assert terminal * q ** (remaining - attempted) > CRITERION * 10.0
    assert remaining < attempted + remaining
    assert projected_promotions(1.0e-3, 1.0) is None
    assert projected_promotions(1.0e-3, None) is None
    assert projected_promotions(1.0e-9, 0.9) == 0.0


def test_figure_reads_the_series_the_negative_control_owns() -> None:
    assert plot_trace.AUGUST_SERIES is replay_august_tail.AUGUST_SERIES
    assert not hasattr(plot_trace, "AUGUST_PROMOTION_RESIDUALS")


def test_figure_places_trip_ends_at_cumulative_promotions() -> None:
    positions, values = plot_trace.trip_points(
        {
            "active_set_residuals": [4.5e-3, 1.0e-3, 4.0e-4],
            "attempted_promotions": 36,
            "promotion_trajectory": [0.0],
        }
    )
    assert positions == [12.0, 24.0, 36.0]
    assert values == [4.5e-3, 1.0e-3, 4.0e-4]


def test_figure_falls_back_to_the_recorded_window() -> None:
    positions, values = plot_trace.trip_points(
        {"promotion_trajectory": [3.0e-4, 2.9e-4], "attempted_promotions": 0}
    )
    assert positions == [0.0, 1.0]
    assert values == [3.0e-4, 2.9e-4]


def test_figure_renders_from_a_recorded_report(tmp_path, monkeypatch) -> None:
    # The style sheet lives in the user's matplotlib config dir, so the
    # rendering check applies the data plumbing and not the local theme.
    monkeypatch.setattr(plot_trace, "_apply_style", lambda: None)
    report = {
        "promotion_trajectory": [4.0e-4, 3.5e-4, 3.43e-4],
        "active_set_residuals": [4.5e-3, 1.0e-3, 4.0e-4],
        "attempted_promotions": 36,
        "terminal_residual": 3.43e-4,
        "q_tail_nine": 0.9862,
    }
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report))
    output = tmp_path / "trace.svg"
    monkeypatch.setattr(
        "sys.argv",
        ["plot_trace", "--stride", str(source), "--out", str(output)],
    )
    plot_trace.main()
    rendered = output.read_text()
    assert rendered.count("<path") > 0
    assert "August" in rendered


def test_august_series_reproduces_the_reported_contraction() -> None:
    measured = tail_contraction(replay_august_tail.AUGUST_SERIES, 9)
    assert measured == pytest.approx(replay_august_tail.REPORTED_Q, abs=5.0e-4)


def test_august_series_reproduces_the_reported_budget() -> None:
    q = tail_contraction(replay_august_tail.AUGUST_SERIES, 9)
    projected = projected_promotions(replay_august_tail.AUGUST_SERIES[-1], q)
    assert projected == pytest.approx(
        replay_august_tail.REPORTED_PROMOTIONS_TO_CRITERION, abs=10.0
    )


def test_record_carries_the_trajectory_scope_beside_the_numbers() -> None:
    result = _solver_result(
        before=[1.0e-3, 9.0e-4], after=[9.0e-4, 8.0e-4], attempted=2
    )
    record = _trajectory_record(result)
    assert record["trajectory_scope"] == "terminal_active_set_trip"
    assert record["trajectory_promotions"] == 2
    assert record["promotion_trajectory"] == [1.0e-3, 9.0e-4, 8.0e-4]


def test_recorded_trajectory_reproduces_its_own_contraction(head: dict) -> None:
    trajectory = head["promotion_trajectory"]
    assert tail_contraction(trajectory, 9) == pytest.approx(
        head["q_tail_nine"], abs=1.0e-12
    )
    assert trajectory[-1] == pytest.approx(head["terminal_residual"], abs=1.0e-15)


def test_head_matches_august_at_the_common_promotion_index(head: dict) -> None:
    # Twelve promotions in, the head sits where August's whole run ended.  The
    # record's headline rests on this, so a change in either series reddens it
    # rather than leaving a stale claim standing.
    head_at_twelve = head["active_set_residuals"][0]
    august_terminal = replay_august_tail.AUGUST_SERIES[-1]
    assert head_at_twelve == pytest.approx(august_terminal, rel=0.02)


def test_fragment_states_the_comparison_at_a_common_index() -> None:
    if not FRAGMENT.exists():
        pytest.skip(f"no evidence fragment at {FRAGMENT}")
    text = FRAGMENT.read_text()
    assert "4.549e-3" in text
    assert "4.590e-3" in text
    assert "192 promotions" in text
    assert "13.4x lower" not in text
    assert "16.5x lower" not in text


def test_head_arm_does_not_reach_the_criterion(head: dict) -> None:
    assert head["terminal_residual"] > CRITERION
    assert head["reached_criterion_in_production_budget"] is False
    assert head["attempted_promotions"] > len(head["promotion_trajectory"]) - 1


def test_reconciliation_passes_and_projects_past_the_attempted_budget(
    head: dict,
) -> None:
    if not RECONCILIATION.exists():
        pytest.skip(f"no recorded reconciliation at {RECONCILIATION}")
    summary = json.loads(RECONCILIATION.read_text())
    assert summary["all_checks_pass"] is True
    (row,) = summary["rows"]
    assert row["projected_promotions_to_criterion"] > head["attempted_promotions"]
    assert row["reached_criterion"] is False


def test_budget_totals_are_reproducible_from_the_recorded_numbers(head: dict) -> None:
    # A total budget is the promotions already spent plus those the measured
    # rate still needs.  Quoting the remaining figure alone against an attempted
    # count mixes a remaining-after quantity with a total one and understates
    # the demand by every promotion already run.
    attempted = head["attempted_promotions"]
    remaining = projected_promotions(head["terminal_residual"], head["q_tail_nine"])
    head_total = attempted + remaining
    august_total = (
        len(replay_august_tail.AUGUST_SERIES)
        - 1
        + replay_august_tail.REPORTED_PROMOTIONS_TO_CRITERION
    )
    assert head_total == pytest.approx(946.0, abs=1.5)
    assert august_total == pytest.approx(437.0, abs=1.5)
    assert head_total / attempted == pytest.approx(4.93, abs=0.01)
    assert head_total / august_total == pytest.approx(2.16, abs=0.01)


def test_fragment_states_the_budget_as_totals() -> None:
    if not FRAGMENT.exists():
        pytest.skip(f"no evidence fragment at {FRAGMENT}")
    text = FRAGMENT.read_text()
    assert "946 in total" in text
    assert "437 in total" in text
    assert "4.9x short" in text
    assert "3.9x short" not in text
