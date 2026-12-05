"""Plot the shell quadrature arms beside each witness cell's metric agreement.

The left panel reads the gate shell's largest certified quotient under the
delivered quadrature of each energy term and under a refined one, so the term
whose rule alone carries the departure is named by which arm moves the mark.
The right panel reads each witness cell's delivered metric diagonal against the
analytic integral of the same basis product, so a metric that is itself too
small is visible rather than only inferred from the quotient.

    python scripts/iron_operator_bound/energy_split_figure.py \
        --shell <shell-arms.json> --witness <witness-split.json> \
        --output <svg> [--raster <png>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from scripts.iron_operator_bound.figure import check_labels, style  # noqa: E402

SUBJECT = "#2e8b57"
POPULATION = "#929292"
BOUND = "#52514e"
ARMS = (
    ("delivered", "delivered"),
    ("boundary-24", "affine boundary at 24"),
    ("volume-24", "volume potential at 24"),
    ("converged", "boundary and volume at 24"),
)


def shell_reading(path):
    """Return the delivered quotient and each arm's excess over the bound."""
    row = json.loads(Path(path).read_text())
    rows = []
    for key, title in ARMS:
        arm = row["arms"].get(key)
        if arm is None:
            continue
        rows.append((title, float(arm["excess"]), key == "delivered"))
    return row, rows


def witness_reading(path):
    """Return each witness cell's delivered metric diagonal over its integral."""
    row = json.loads(Path(path).read_text())
    return [
        (int(cell["cell"]), float(cell["ratio_total"]) - 1.0)
        for cell in row["metric_ratios"]
    ]


def arm_panel(axis, rows):
    """Draw each quadrature arm's excess over the bound."""
    scale = 1.0e-8
    positions = list(range(len(rows)))[::-1]
    drawn = [value / scale for _, value, _ in rows]
    low = min(min(drawn), 0.0) - 0.6
    high = max(max(drawn), 0.0) * 1.15 + 0.4
    axis.axvline(0.0, color=BOUND, linewidth=1.2, linestyle=(0, (1, 3)), zorder=0)
    for position, (title, value, subject), value_drawn in zip(
        positions, rows, drawn, strict=True
    ):
        axis.plot(
            [0.0, value_drawn],
            [position, position],
            color=POPULATION,
            linewidth=0.8,
            zorder=1,
        )
        axis.plot(
            [value_drawn],
            [position],
            marker="o",
            markersize=11 if subject else 9,
            markerfacecolor=SUBJECT if subject else "none",
            markeredgecolor=SUBJECT if subject else POPULATION,
            markeredgewidth=1.8,
            linestyle="none",
            zorder=3,
        )
        axis.annotate(
            f"{value_drawn:.3f}",
            xy=(value_drawn, position),
            xytext=(14, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            color=SUBJECT if subject else "#0b0b0b",
        )
    axis.set_yticks(positions)
    axis.set_yticklabels([title for title, _, _ in rows])
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.set_xlim(low, high)
    axis.set_xlabel("excess over the demagnetisation bound [1e-8]")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))


def metric_panel(axis, rows):
    """Draw each witness cell's metric diagonal against its analytic integral."""
    worst = max(abs(value) for _, value in rows)
    decade = int(np.floor(np.log10(worst))) if worst > 0.0 else 0
    scale = 10.0**decade
    positions = list(range(len(rows)))
    drawn = [value / scale for _, value in rows]
    axis.axvline(0.0, color=BOUND, linewidth=1.2, linestyle=(0, (1, 3)), zorder=0)
    axis.plot(
        drawn,
        positions,
        linestyle="none",
        marker="o",
        markersize=9,
        color=SUBJECT,
        zorder=3,
    )
    for position, value, value_drawn in zip(
        positions, (value for _, value in rows), drawn, strict=True
    ):
        axis.annotate(
            f"{value:+.1e}",
            xy=(value_drawn, position),
            xytext=(12, 9),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=13,
            color="#0b0b0b",
        )
    axis.set_xlim(min(drawn) - 1.0, max(drawn) + 6.0)
    axis.set_yticks(positions)
    axis.set_yticklabels([str(cell) for cell, _ in rows])
    axis.set_ylim(-0.7, len(rows) - 0.3)
    axis.set_xlabel(f"metric / integral - 1 [1e{decade}]")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.set_ylabel("witness cell")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path)
    args = parser.parse_args()

    shell, arms = shell_reading(args.shell)
    cells = witness_reading(args.witness)
    if not arms or not cells:
        raise SystemExit("no arm or cell reading to plot")

    style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14.0, 7.2), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    figure.subplots_adjust(left=0.20, right=0.975, top=0.86, bottom=0.20, wspace=0.42)
    arm_panel(left, arms)
    metric_panel(right, cells)

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=11.0,
            markerfacecolor=SUBJECT,
            markeredgecolor=SUBJECT,
            markeredgewidth=1.8,
            label="delivered quadrature",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=9.0,
            markerfacecolor="none",
            markeredgecolor=POPULATION,
            markeredgewidth=1.8,
            label="refined quadrature",
        ),
    ]
    figure.legend(
        handles=handles,
        frameon=False,
        fontsize=14,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.015),
    )

    check_labels(figure)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    print(f"wrote {args.output}")
    if args.raster is not None:
        figure.savefig(args.raster, format="png", dpi=200)
        print(f"wrote {args.raster}")


if __name__ == "__main__":
    main()
