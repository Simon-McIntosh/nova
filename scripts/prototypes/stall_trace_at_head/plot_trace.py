"""Plot the MAST 21978/35 pure residual against promotion, at head beside August.

The figure compares the production-budget trace measured here on the 33-point
(stride) and 65-point (stored) lattices with the August trace on the same arm.
The August series is the post-routing retrace recorded in
``crew/reports/s16-landing-20260826/residual-stall-characterization.md``; its
first value and terminal are exact and the intermediate promotion-scale values
are the eight significant digits that report prints.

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


# Post-routing August retrace (origin/main a6f3db2b), promotion scale 0..12.
AUGUST_PROMOTION_RESIDUALS = [
    0.006699021397243278,
    0.00646193,
    0.01170399,
    0.00604806,
    0.00586312,
    0.00568501,
    0.00551142,
    0.00534189,
    0.00517842,
    0.00501998,
    0.00486539,
    0.00471825,
    0.0045902694042077455,
]

SUBJECT_COLORS = ("#2b6cb0", "#2e8b57")  # 33-point, 65-point
REFERENCE_COLOR = "#333333"
LIMIT_COLOR = "#888888"
CRITERION = 1.0e-8


def _trajectory(path: Path) -> tuple[list[float], dict]:
    report = json.loads(path.read_text())
    return report["promotion_trajectory"], report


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
    stride_values, stride_report = _trajectory(arguments.stride)
    full_values, full_report = (
        _trajectory(arguments.full) if arguments.full is not None else ([], {})
    )

    figure, axes = plt.subplots(figsize=(14, 7.2), dpi=100)
    trace_axes(axes, DEFAULT_INK)
    series = (
        (
            AUGUST_PROMOTION_RESIDUALS,
            "August (33 point, post-routing)",
            REFERENCE_COLOR,
            "--",
            2.4,
        ),
        (stride_values, "head, 33 point", SUBJECT_COLORS[0], "-", 3.0),
    ) + (
        ((full_values, "head, 65 point", SUBJECT_COLORS[1], "-", 2.6),)
        if full_values
        else ()
    )
    for values, label, color, linestyle, width in series:
        promotion = np.arange(len(values))
        finite = np.asarray(values, dtype=float)
        valid = np.isfinite(finite) & (finite > 0.0)
        axes.semilogy(
            promotion[valid],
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
    axes.set_xlabel("Newton promotion")
    axes.set_ylabel("relative sup residual")
    axes.set_xlim(0, max(len(stride_values), len(full_values), 13) - 1)
    figure.legend(
        loc="upper center",
        ncol=4,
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
