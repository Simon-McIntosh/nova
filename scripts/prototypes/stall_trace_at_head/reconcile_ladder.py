"""Recompute the ladder's tail contraction from its recorded residual arrays.

The measurement job imported the driver before its final refactor of the
tail-contraction helper, so the head contraction is recomputed here from the
arrays the job wrote, through the committed ``contraction.tail_contraction``.
A recorded q that disagrees with this recomputation is a defect in the record,
not a difference of method.

Run from the repository root with the shared environment interpreter.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from contraction import tail_contraction


AUGUST_Q = 0.96987
AUGUST_BUDGET = 425
CRITERION = 1.0e-8


def _projected_promotions(terminal: float, q: float | None) -> float | None:
    if q is None or not 0.0 < q < 1.0 or terminal <= CRITERION:
        return 0.0 if terminal <= CRITERION else None
    return math.log(CRITERION / terminal) / math.log(q)


def _row(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text())
    trajectory = [float(value) for value in report["promotion_trajectory"]]
    q_nine = tail_contraction(trajectory, 9)
    q_full = tail_contraction(trajectory, max(len(trajectory) - 1, 1))
    terminal = trajectory[-1] if trajectory else float("nan")
    return {
        "path": str(path),
        "grid_points": report["grid_points"],
        "grid_nodes": report["grid_nodes"],
        "promotions": report["promotion_budget"],
        "attempted_promotions": report["attempted_promotions"],
        "accepted_promotions": report["accepted_promotions"],
        "terminal_residual": terminal,
        "recorded_terminal_residual": report["terminal_residual"],
        "q_tail_nine": q_nine,
        "recorded_q_tail_nine": report["q_tail_nine"],
        "q_full": q_full,
        "q_matches_record": (
            report["q_tail_nine"] is None
            or q_nine is None
            or abs(q_nine - report["q_tail_nine"]) <= 1.0e-12
        ),
        "terminal_matches_record": abs(terminal - report["terminal_residual"])
        <= 1.0e-15,
        "reached_criterion": terminal <= CRITERION,
        "projected_promotions_to_criterion": _projected_promotions(terminal, q_nine),
        "termination_reason": report["termination_reason"],
        "active_set_iterations": report["active_set_iterations"],
        "active_set_residuals": report["active_set_residuals"],
        "promotion_trajectory": trajectory,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=Path, required=True)
    parser.add_argument("--full", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()

    rows = [_row(arguments.stride)]
    if arguments.full is not None:
        rows.append(_row(arguments.full))
    for row in rows:
        row["q_ratio_to_august"] = (
            row["q_tail_nine"] / AUGUST_Q if row["q_tail_nine"] else None
        )
    summary = {
        "august": {
            "q_tail_nine": AUGUST_Q,
            "projected_promotions_to_criterion": AUGUST_BUDGET,
        },
        "rows": rows,
        "all_checks_pass": all(
            row["q_matches_record"] and row["terminal_matches_record"]
            for row in rows
        ),
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(
        {
            "all_checks_pass": summary["all_checks_pass"],
            "rows": [
                {
                    key: row[key]
                    for key in (
                        "grid_points",
                        "grid_nodes",
                        "terminal_residual",
                        "q_tail_nine",
                        "reached_criterion",
                        "projected_promotions_to_criterion",
                    )
                }
                for row in rows
            ],
        },
        indent=2,
        sort_keys=True,
    ))
    return 0 if summary["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())