"""Draw the topology read's analytic acceptance: amplitude, order and positions.

The error is the per-cell area-fraction error normalised to the median cell
area, which is the unit the design budget is stated in.  The order panel fits
the fixed physical-radius arm, where the smooth set is second order; the
amplitude panel is the read's own moving-floor arm, where the smooth set is
first order by construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

COLOUR = {"limited": "#3366cc", "diverted": "#7a3fa0"}
LABEL = {"limited": "limited", "diverted": "diverted"}
NEUTRAL = "#929292"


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

    # (a) amplitude: every cell's error against the case's budget.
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
        axes.plot(cells, ratio, marker="o", color=COLOUR[kind], zorder=3)
        axes.annotate(
            f"{LABEL[kind]} {ratio[-1]:.2f}",
            (cells[-1], ratio[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=COLOUR[kind],
            fontsize=14,
        )
    axes.axhline(1.0, color=NEUTRAL, linewidth=1.2, linestyle=":", zorder=1)
    axes.text(540, 1.10, "budget", color=NEUTRAL, fontsize=14, va="bottom")
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("realised cells")
    axes.set_ylabel("worst cell error / design budget")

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
        axes.loglog(pitch, error, marker="o", color=COLOUR[kind], zorder=3)
        axes.loglog(
            pitch,
            np.exp(np.polyval(fit, np.log(pitch))),
            color=COLOUR[kind],
            linewidth=1.2,
            zorder=2,
        )
        axes.annotate(
            f"{LABEL[kind]} order {fit[0]:.2f}",
            (pitch[0], error[0]),
            xytext=(4, 8),
            textcoords="offset points",
            color=COLOUR[kind],
            fontsize=14,
        )
    axes.set_xlabel("cell pitch [m]")
    axes.set_ylabel("smooth-cell error [regular units]")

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
        axes.plot(
            cells,
            [row["axis_error_pitches"] for row in rows],
            marker="o",
            color=COLOUR[kind],
            zorder=3,
        )
        saddle = [row["saddle_error_pitches"] for row in rows]
        if any(value is not None for value in saddle):
            axes.plot(
                cells,
                list(saddle),
                marker="s",
                fillstyle="none",
                color=COLOUR[kind],
                zorder=3,
            )
            axes.annotate(
                "X-point",
                (cells[-1], saddle[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=COLOUR[kind],
                fontsize=14,
            )
        axes.annotate(
            f"{LABEL[kind]} axis",
            (cells[-1], rows[-1]["axis_error_pitches"]),
            xytext=(6, -12),
            textcoords="offset points",
            va="center",
            color=COLOUR[kind],
            fontsize=14,
        )
    axes.axhline(1.0, color=NEUTRAL, linewidth=1.2, linestyle=":", zorder=1)
    axes.text(540, 1.04, "one pitch",
              color=NEUTRAL, fontsize=14, va="bottom")
    axes.set_xscale("log")
    axes.set_xlabel("realised cells")
    axes.set_ylabel("null error [pitches]")
    axes.set_ylim(bottom=0.0)

    for axes in panels:
        axes.grid(False)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        axes.tick_params(direction="out")

    figure.tight_layout()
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