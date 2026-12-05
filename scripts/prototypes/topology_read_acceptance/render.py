"""Draw the topology read's analytic acceptance: amplitude, order and positions.

The error is the per-cell area-fraction error normalised to the median cell
area, which is the unit the amplitude clause is stated in.  The order panel fits
the fixed physical-radius arm, where the smooth set is second order; the
amplitude panel is the read's own moving-floor arm, where the smooth set is
first order by construction.  The position panel is logarithmic because the
read places both nulls to machine precision against a one-pitch clause.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator

COLOUR = {"limited": "#3366cc", "diverted": "#7a3fa0"}
LABEL = {"limited": "limited", "diverted": "diverted"}
NEUTRAL = "#929292"
MARKER = {"limited": "o", "diverted": "s"}


def _style(axes):
    axes.grid(False)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    axes.tick_params(direction="out")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance", required=True)
    parser.add_argument("--fixed-rows", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()

    acceptance = json.loads(Path(arguments.acceptance).read_text())
    order_rows = []
    for path in arguments.fixed_rows:
        order_rows.extend(json.loads(Path(path).read_text()))

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "axes.linewidth": 1.2,
            "lines.linewidth": 2.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
        }
    )
    figure, panels = plt.subplots(1, 3, figsize=(14, 7.2), dpi=100)

    # (a) amplitude: worst cell's error against the case's design budget.
    axes = panels[0]
    for kind in COLOUR:
        rows = sorted(
            [row for row in acceptance if row["case"] == kind],
            key=lambda row: row["cells"],
        )
        if not rows:
            continue
        cells = [row["cells"] for row in rows]
        ratio = [
            max(row["smooth_max_error"], row["saddle_max_error"]) / row["budget"]
            for row in rows
        ]
        axes.plot(cells, ratio, marker=MARKER[kind], color=COLOUR[kind], zorder=3)
    axes.axhline(1.0, color=NEUTRAL, linewidth=1.2, linestyle=":", zorder=1)
    axes.text(
        0.98,
        0.93,
        "design budget",
        color=NEUTRAL,
        fontsize=14,
        ha="right",
        va="top",
        transform=axes.transAxes,
    )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(480, 12000)
    axes.set_ylim(0.1, 1.6)
    axes.xaxis.set_major_locator(FixedLocator([1e3, 1e4]))
    axes.xaxis.set_major_formatter(FixedFormatter(["1000", "10000"]))
    axes.set_xlabel("realised cells")
    axes.set_ylabel("worst cell error / budget")

    # (b) order: fixed physical-radius arm, log-log against the pitch.
    axes = panels[1]
    for kind in COLOUR:
        rows = sorted(
            [row for row in order_rows if row["case"] == kind],
            key=lambda row: row["pitch"],
        )
        if not rows:
            continue
        pitch = np.asarray([row["pitch"] for row in rows])
        error = np.asarray([row["smooth_max"] for row in rows])
        fit = np.polyfit(np.log(pitch), np.log(error), 1)
        axes.loglog(pitch, error, marker=MARKER[kind], color=COLOUR[kind], zorder=3)
        axes.loglog(
            pitch,
            np.exp(np.polyval(fit, np.log(pitch))),
            color=COLOUR[kind],
            linewidth=1.2,
            zorder=2,
        )
        if kind == "limited":
            axes.annotate(
                f"{LABEL[kind]} fit order {fit[0]:.2f}",
                (0.03, 0.24),
                xycoords="axes fraction",
                color=COLOUR[kind],
                fontsize=14,
            )
        else:
            axes.text(
                0.03,
                0.97,
                f"{LABEL[kind]} fit order {fit[0]:.2f}",
                transform=axes.transAxes,
                color=COLOUR[kind],
                fontsize=14,
                va="top",
                ha="left",
            )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(0.026, 0.62)
    axes.set_ylim(2e-5, 0.09)
    axes.xaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.4]))
    axes.xaxis.set_major_formatter(
        FixedFormatter(["0.03", "0.05", "0.1", "0.2", "0.4"])
    )
    axes.xaxis.set_minor_locator(FixedLocator([]))
    axes.yaxis.set_major_locator(LogLocator(base=10.0))
    axes.set_xlabel("cell pitch [m]")
    axes.set_ylabel("smooth-cell error [cell areas]")

    # (c) positions: axis and admitted X-point error in pitches.
    axes = panels[2]
    for kind in COLOUR:
        rows = sorted(
            [row for row in acceptance if row["case"] == kind],
            key=lambda row: row["cells"],
        )
        if not rows:
            continue
        cells = [row["cells"] for row in rows]
        axis_error = [max(row["axis_error_pitches"], 1e-16) for row in rows]
        axes.plot(
            cells,
            axis_error,
            marker=MARKER[kind],
            color=COLOUR[kind],
            zorder=3,
        )
        saddle = [row["saddle_error_pitches"] for row in rows]
        if any(value is not None for value in saddle):
            axes.plot(
                cells,
                [
                    max(value, 1e-16) if value is not None else np.nan
                    for value in saddle
                ],
                marker=MARKER[kind],
                fillstyle="none",
                linestyle="none",
                color=COLOUR[kind],
                zorder=3,
            )
    axes.axhline(1.0, color=NEUTRAL, linewidth=1.2, linestyle=":", zorder=1)
    axes.text(
        0.98,
        0.93,
        "one pitch",
        color=NEUTRAL,
        fontsize=14,
        ha="right",
        va="top",
        transform=axes.transAxes,
    )
    axes.text(
        0.03,
        0.30,
        "axis and admitted X-point\nlie at machine precision",
        color=NEUTRAL,
        fontsize=14,
        ha="left",
        va="top",
        transform=axes.transAxes,
    )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(480, 12000)
    axes.set_ylim(1e-16, 3.0)
    axes.xaxis.set_major_locator(FixedLocator([1e3, 1e4]))
    axes.xaxis.set_major_formatter(FixedFormatter(["1000", "10000"]))
    axes.yaxis.set_major_locator(FixedLocator([1e-12, 1e-8, 1e-4, 1e0]))
    axes.set_xlabel("realised cells")
    axes.set_ylabel("null error [pitches]")

    for axes in panels:
        _style(axes)

    handles = [
        Line2D([], [], color=COLOUR[kind], marker=MARKER[kind], label=LABEL[kind])
        for kind in COLOUR
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "png"):
        figure.savefig(
            output / f"topology-read-acceptance.{extension}",
            dpi=100,
            facecolor="white",
        )
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
