"""Summarise the 500-pass stored-case run into one per-case record.

The driver writes one result JSON and one stdout log per case. This reads both
and reports, per case: whether the applied flux update reached the tolerance,
the pass it reached it or the pass its update stopped falling (the pass holding
the smallest update, 1-based like the driver's pass numbers), the terminal and
first-pass misfits, the per-pass update/misfit/wall history, the reconstructed
plasma current and its relative error, the 1.10 gain-error control, the parity
scorer's verdict or refusal, and whether the machine was read or built.

A case that converged to a map its own rows score worse than its first pass is
flagged: it is not the fit's baseline, and the fragment records both misfits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# output directory name, which is also the name the driver gives the result
# JSON and the top-level log; the case name inside the JSON can differ
CASES = ("solovev", "tcv", "mastu", "iter-stored")


def _pass_walls(log: Path) -> list[float]:
    """Return the per-pass wall in seconds, read from the driver's PASS lines."""
    walls: list[float] = []
    if not log.exists():
        return walls
    previous = 0.0
    for line in log.read_text().splitlines():
        if not line.startswith("PASS "):
            continue
        try:
            record = json.loads(line[len("PASS ") :])
        except json.JSONDecodeError:
            continue
        cumulative = float(record.get("wall", 0.0))
        walls.append(cumulative - previous)
        previous = cumulative
    return walls


def _cache_receipt(log: Path) -> str | None:
    if not log.exists():
        return None
    for line in log.read_text().splitlines():
        if line.startswith("CACHE fixture="):
            return line
    return None


def _tolerance_pass(updates: list[float], tolerance: float) -> int | None:
    """Return the pass whose update first fell to the tolerance, 1-based.

    Read from the update history rather than assumed from the terminal pass: a
    fit that crossed the tolerance before its last pass, or one that stopped
    short of it, is then reported as what its own history records. A walk that
    never reaches the tolerance has no such pass.
    """
    for index, update in enumerate(updates):
        if update <= tolerance:
            return index + 1
    return None


def _stopped_falling(updates: list[float]) -> tuple[int, bool]:
    """Return (pass holding the smallest update, is it the last pass), 1-based."""
    if not updates:
        return 0, False
    smallest = min(range(len(updates)), key=lambda index: updates[index])
    return smallest + 1, (smallest + 1 == len(updates))


def summarise(root: Path, token: str) -> dict:
    result_path = root / token / f"{token}-result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    updates = list(result.get("pass_flux_update", []))
    misfits = list(result.get("pass_misfit", []))
    walls = _pass_walls(root / f"{token}.log")
    converged = bool(result.get("converged"))
    passes = len(updates)
    tolerance = float(result.get("flux_tolerance") or 1.0e-10)
    tolerance_pass = _tolerance_pass(updates, tolerance)
    min_pass, still_falling = _stopped_falling(updates)
    pass1_misfit = misfits[0] if misfits else None
    terminal_misfit = result.get("terminal_misfit")
    worse_than_start = bool(
        converged
        and pass1_misfit is not None
        and terminal_misfit is not None
        and terminal_misfit > pass1_misfit
    )
    reconstructed = result.get("reconstructed_plasma_current_a")
    stored = result.get(
        "stored_plasma_current_a", result.get("generating_plasma_current_a")
    )
    relative_error = None
    if reconstructed is not None and stored:
        relative_error = abs(float(reconstructed) - float(stored)) / abs(float(stored))
    return dict(
        case=result.get("case", token),
        construction=result.get("construction"),
        label=result.get("label"),
        converged=converged,
        passes=passes,
        flux_tolerance=tolerance,
        tolerance_pass=tolerance_pass,
        tolerance_history_disagrees=converged != (tolerance_pass is not None),
        update_stopped_falling_pass=min_pass,
        update_still_falling_at_last_pass=still_falling,
        stopped_improving_pass_receipt=result.get("stopped_improving_pass"),
        pass1_misfit=pass1_misfit,
        terminal_misfit=terminal_misfit,
        converged_to_worse_map=worse_than_start,
        last_flux_update=result.get("last_flux_update"),
        axis_lost_pass=result.get("axis_lost_pass"),
        stalled_pass=result.get("stalled_pass"),
        rejected_pass=result.get("rejected_pass"),
        reconstructed_plasma_current_a=reconstructed,
        stored_plasma_current_a=stored,
        relative_current_error=relative_error,
        scaled_control_judged=result.get("scaled_control_judged"),
        scaled_control_relative_error=result.get("scaled_control_relative_error"),
        scaled_control_fired=result.get("scaled_control_fired"),
        scaled_control_error=result.get("scaled_control_error"),
        bands_applied=result.get("bands_applied"),
        scores=result.get("scores"),
        scores_error=result.get("scores_error"),
        flux_map_error_over_span=result.get("flux_map_error_over_span"),
        bands_met=result.get("bands_met"),
        pass_flux_update=updates,
        pass_misfit=misfits,
        pass_wall_seconds=walls,
        cache_receipt=_cache_receipt(root / f"{token}.log"),
        error=result.get("error"),
    )


def _history_table(record: dict) -> str:
    """Return one case's per-pass history as collapsible HTML."""
    updates = record.get("pass_flux_update") or []
    misfits = record.get("pass_misfit") or []
    walls = record.get("pass_wall_seconds") or []
    if not updates:
        return ""
    rows = []
    for index, update in enumerate(updates):
        misfit = misfits[index] if index < len(misfits) else None
        wall = walls[index] if index < len(walls) else None
        rows.append(
            "<tr><td>%d</td><td>%.6g</td><td>%s</td><td>%s</td></tr>"
            % (
                index + 1,
                update,
                "%.6g" % misfit if misfit is not None else "",
                "%.1f" % wall if wall is not None else "",
            )
        )
    return (
        "<details><summary>%s per-pass history (%d passes)</summary>"
        "<table><thead><tr><th>Pass</th><th>Flux update / span</th>"
        "<th>Misfit</th><th>Pass wall [s]</th></tr></thead><tbody>%s</tbody></table>"
        "</details>" % (record.get("case"), len(updates), "".join(rows))
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="the driver's output root")
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--html-out")
    args = parser.parse_args(argv)
    root = Path(args.output)
    records = [summarise(root, token) for token in CASES]
    Path(args.json_out).write_text(json.dumps(records, indent=2))
    if args.html_out:
        Path(args.html_out).write_text(
            "\n".join(_history_table(record) for record in records)
        )
    for record in records:
        print(
            json.dumps(
                {
                    key: record[key]
                    for key in (
                        "case",
                        "converged",
                        "passes",
                        "tolerance_pass",
                        "update_stopped_falling_pass",
                        "pass1_misfit",
                        "terminal_misfit",
                        "converged_to_worse_map",
                        "relative_current_error",
                        "scaled_control_fired",
                        "scores_error",
                    )
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
