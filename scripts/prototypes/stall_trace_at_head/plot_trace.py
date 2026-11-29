"""Plot the MAST 21978/35 pure residual against promotion, at head beside August.

Both series are drawn against cumulative promotion, so the head's extra work is
visible rather than hidden: the August diagnostic ran its twelve promotions in
one trip, while the head solve ran sixteen active-set trips and spent 192
promotions to reach its terminal residual.  The head series is the residual at
each trip's end, placed at the promotion count that trip reached, because the
solver records a per-promotion residual only for the trip it last solved.

The August series has one owner, ``replay_august_tail.AUGUST_SERIES``, so the
figure and the negative control cannot drift apart.

Run from the repository root with the shared environment interpreter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nova.media.ink import DEFAULT_INK, trace_axes  # noqa: E402
from replay_august_tail import AUGUST_SERIES  # noqa: E402

SUBJECT_COLORS = ("#2b6cb0", "#2e8b57")  # 33-point, 65-point
REFERENCE_COLOR = "#333333"
LIMIT_COLOR = "#888888"
CRITERION = 1.0e-8


def _trajectory(path: Path) -> tuple[list[float], dict]:
    report = json.loads(path.read_text())
    return report["promotion_trajectory"], report


def trip_points(report: dict) -> tuple[list[float], list[float]]:
    """Return each active-set trip's end, as a cumulative promotion index.

    The per-promotion residual is recorded only for the trip the solver last solved,
    so a solve-wide series is the residual at the end of every trip, placed at the
    cumulative promotion count that trip reached.  The solve's attempted
    promotions divided by its trip count is the spacing, which is exact when
    every trip ran its Newton cap and is the only spacing the record supports
    when it is not.
    """
    residuals = [float(value) for value in report.get("active_set_residuals") or []]
    attempted = int(report.get("attempted_promotions") or 0)
    if len(residuals) < 2 or attempted <= 0:
        values = report["promotion_trajectory"]
        return [float(index) for index in range(len(values))], values
    spacing = attempted / len(residuals)
    return [spacing * (index + 1) for index in range(len(residuals))], residuals


def _data_ink_sheet() -> str:
    """Return the data-ink sheet by name, or by path when the config dir is moved."""
    candidates = (
        Path.home() / ".config" / "matplotlib" / "stylelib" / "data-ink.mplstyle",
        Path(matplotlib.get_configdir()) / "stylelib" / "data-ink.mplstyle",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return "data-ink"


def _apply_style() -> None:
    plt.style.use(_data_ink_sheet())
    plt.rcParams.update(
        {
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "axes.linewidth": 1.2,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=Path, required=True)
    parser.add_argument("--full", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()

    _apply_style()
    _, stride_report = _trajectory(arguments.stride)
    stride_promotions, stride_values = trip_points(stride_report)
    full_report = _trajectory(arguments.full)[1] if arguments.full is not None else {}
    full_promotions, full_values = trip_points(full_report) if full_report else ([], [])

    figure, axes = plt.subplots(figsize=(14, 7.2), dpi=100)
    trace_axes(axes, DEFAULT_INK)
    series = (
        (
            [float(index) for index in range(len(AUGUST_SERIES))],
            AUGUST_SERIES,
            "August (12 promotions, whole run)",
            REFERENCE_COLOR,
            "--",
            2.4,
        ),
        (
            stride_promotions,
            stride_values,
            "head, 33 point (16 active-set trips)",
            SUBJECT_COLORS[0],
            "-",
            3.0,
        ),
    ) + (
        (
            (
                full_promotions,
                full_values,
                "head, 65 point",
                SUBJECT_COLORS[1],
                "-",
                2.6,
            ),
        )
        if full_values
        else ()
    )
    for promotion, values, label, color, linestyle, width in series:
        finite = np.asarray(values, dtype=float)
        positions = np.asarray(promotion, dtype=float)
        valid = np.isfinite(finite) & (finite > 0.0)
        axes.semilogy(
            positions[valid],
            finite[valid],
            linestyle=linestyle,
            color=color,
            linewidth=width,
            marker="o",
            markersize=4.0,
            label=label,
            zorder=3 if "head" in label else 2,
        )
    axes.axhline(
        CRITERION,
        color=LIMIT_COLOR,
        linestyle=":",
        linewidth=1.2,
        label="criterion 1e-8",
        zorder=1,
    )
    axes.set_xlabel("cumulative Newton promotion")
    axes.set_ylabel("relative sup residual")
    axes.set_xlim(0, max([*stride_promotions, *full_promotions, 12.0]) * 1.03)
    figure.legend(
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    figure.subplots_adjust(top=0.86, bottom=0.11, left=0.09, right=0.98)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.out, dpi=100)
    print(
        json.dumps(
            {
                "stride_terminal": stride_report["terminal_residual"],
                "full_terminal": full_report.get("terminal_residual"),
                "stride_q_tail_nine": stride_report["q_tail_nine"],
                "full_q_tail_nine": full_report.get("q_tail_nine"),
                "figure": str(arguments.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
