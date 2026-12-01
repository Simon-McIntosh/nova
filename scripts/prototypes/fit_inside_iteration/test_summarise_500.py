"""Guards for the analysis the stored-case record rests on.

The record's pass numbers, per-pass walls and tolerance crossing are produced
by :mod:`summarise_500`, and a wrong one of those is invisible in the delivered
table: it reads as a plausible pass. These tests pin each to its own input, so
a summariser that assumed its answers rather than reading them fails here
rather than in the record.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).with_name("summarise_500.py")
SPEC = importlib.util.spec_from_file_location("summarise_500", MODULE_PATH)
summarise_500 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summarise_500)


def test_tolerance_pass_is_read_from_the_history_not_the_last_pass():
    """A walk that crossed early reports where it crossed."""
    updates = [1.0, 1.0e-11, 1.0e-12, 1.0e-13]
    assert summarise_500._tolerance_pass(updates, 1.0e-10) == 2


def test_tolerance_pass_is_none_when_the_walk_never_reached_it():
    """A budget result is not reported as a tolerance crossing."""
    updates = [1.0, 1.0e-4, 5.0e-8]
    assert summarise_500._tolerance_pass(updates, 1.0e-10) is None


def test_tolerance_pass_holds_a_tolerance_change():
    """The pass follows the tolerance it is given, not a fixed 1e-10."""
    updates = [1.0, 1.0e-7, 1.0e-9]
    assert summarise_500._tolerance_pass(updates, 1.0e-8) == 3
    assert summarise_500._tolerance_pass(updates, 1.0e-10) is None


def test_stopped_falling_reports_the_pass_holding_the_smallest_update():
    assert summarise_500._stopped_falling([1.0, 0.5, 0.2]) == (3, True)
    assert summarise_500._stopped_falling([1.0, 0.2, 0.5]) == (2, False)
    assert summarise_500._stopped_falling([]) == (0, False)


def test_pass_walls_are_successive_differences_of_the_cumulative_wall(tmp_path):
    """The driver prints a cumulative wall, and the table needs the delta."""
    log = tmp_path / "case.log"
    log.write_text(
        "PASS "
        + json.dumps({"index": 0, "wall": 10.0})
        + "\nnoise\n"
        + "PASS "
        + json.dumps({"index": 1, "wall": 16.5})
        + "\n"
        + "PASS "
        + json.dumps({"index": 2, "wall": 25.0})
        + "\n"
    )
    assert summarise_500._pass_walls(log) == pytest.approx([10.0, 6.5, 8.5])


def test_pass_walls_are_empty_without_a_log(tmp_path):
    assert summarise_500._pass_walls(tmp_path / "absent.log") == []


def _write_case(root: Path, token: str, rows: dict) -> None:
    directory = root / token
    directory.mkdir(parents=True)
    (directory / f"{token}-result.json").write_text(json.dumps(rows))


def test_summarise_reports_a_disagreement_between_the_flag_and_the_history(
    tmp_path,
):
    """A converged flag with no crossing in the history is visible, not hidden."""
    _write_case(
        tmp_path,
        "case",
        {
            "case": "case",
            "converged": True,
            "pass_flux_update": [1.0, 1.0e-5],
            "pass_misfit": [2.0, 1.0],
            "terminal_misfit": 1.0,
            "flux_tolerance": 1.0e-10,
        },
    )
    record = summarise_500.summarise(tmp_path, "case")
    assert record["tolerance_pass"] is None
    assert record["tolerance_history_disagrees"] is True


def test_summarise_reads_the_crossing_pass_and_the_terminal_misfit(tmp_path):
    _write_case(
        tmp_path,
        "case",
        {
            "case": "case",
            "converged": True,
            "pass_flux_update": [1.0, 1.0e-11, 1.0e-12],
            "pass_misfit": [5.0, 4.0, 4.5],
            "terminal_misfit": 4.5,
            "flux_tolerance": 1.0e-10,
        },
    )
    record = summarise_500.summarise(tmp_path, "case")
    assert record["tolerance_pass"] == 2
    assert record["tolerance_history_disagrees"] is False
    assert record["pass1_misfit"] == 5.0
    assert record["converged_to_worse_map"] is False


def test_history_table_carries_one_row_per_pass():
    record = {
        "case": "case",
        "pass_flux_update": [1.0, 1.0e-3],
        "pass_misfit": [2.0, 1.0],
        "pass_wall_seconds": [3.0, 4.0],
    }
    table = summarise_500._history_table(record)
    assert table.count("<tr><td>") == 2
    assert "2 passes" in table
