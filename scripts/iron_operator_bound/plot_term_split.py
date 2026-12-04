"""Plot the excess after each interaction class is replaced by a refined arm.

The patch control rebuilds every class through the same patch path at
production settings and must land on the published excess; each class arm
replaces only that class with a refined reference.  A class whose replacement
moves the excess is the one carrying the defect; a class whose replacement
leaves it in place is cleared.  The axis carries the excess over the bound in
units of one part in a hundred million, anchored on the bound, so an arm that
moves the reading by a part in a hundred million and an arm that moves it by a
tenth are legible together.

    python scripts/iron_operator_bound/plot_term_split.py \
        --run-dir <arm output> --control <control certify json> \
        --published <published certify json> --output <svg> [--raster <png>]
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

CLASSES = ("self", "adjacent", "near", "far")
TITLES = {
    "self": "self-cell replaced",
    "adjacent": "adjacent replaced",
    "near": "regular-near replaced",
    "far": "far replaced",
}
SUBJECT = "#2e8b57"
POPULATION = "#929292"
BOUND = "#52514e"


def excess(path):
    """Return a receipt's excess over the bound, or ``None`` when absent."""
    if not Path(path).exists():
        return None
    row = json.loads(Path(path).read_text())
    if row.get("maximum") is None:
        return None
    return float(row["maximum"]) - 1.0


def arm_excess(path):
    """Return an arm receipt's certified excess, or ``None`` when absent."""
    if not Path(path).exists():
        return None
    row = json.loads(Path(path).read_text())
    certificate = row.get("certificate") or {}
    if certificate.get("maximum") is None:
        return None
    return float(certificate["maximum"]) - 1.0


def readings(run_dir, control, published):
    rows = [
        ("published span rule", excess(published), "compare"),
        ("patch control", excess(control), "compare"),
    ]
    for name in CLASSES:
        value = arm_excess(Path(run_dir) / f"arm-{name}.json")
        if value is not None:
            rows.append((TITLES[name], value, "measured"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path)
    args = parser.parse_args()

    rows = readings(args.run_dir, args.control, args.published)
    if not any(role == "measured" for _, _, role in rows):
        raise SystemExit("no arm certificate to plot")

    style()
    values = np.asarray([value for _, value, _ in rows])
    scale = 1.0e-8
    drawn = values / scale
    figure, axes = plt.subplots(figsize=(14.0, 7.2))
    figure.subplots_adjust(left=0.26, right=0.965, top=0.93, bottom=0.19)
    positions = list(range(len(rows)))[::-1]

    low = min(float(np.min(drawn)), 0.0) - 0.7
    high = float(np.max(drawn)) * 1.15 + 0.4
    axes.axvline(0.0, color=BOUND, linewidth=1.2, linestyle=(0, (1, 3)), zorder=0)

    for position, (label, value, role) in zip(positions, rows, strict=True):
        colour = SUBJECT if role == "measured" else POPULATION
        drawn_value = value / scale
        axes.plot(
            [0.0, drawn_value],
            [position, position],
            color=POPULATION,
            linewidth=0.8,
            zorder=1,
        )
        axes.plot(
            [drawn_value],
            [position],
            marker="o",
            markersize=11 if role == "measured" else 8,
            markerfacecolor=SUBJECT if role == "measured" else "none",
            markeredgecolor=colour,
            markeredgewidth=1.8,
            linestyle="none",
            zorder=3,
        )
        axes.annotate(
            f"{drawn_value:.2f}",
            xy=(drawn_value, position),
            xytext=(14, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            color=SUBJECT if role == "measured" else "#0b0b0b",
        )

    axes.set_yticks(positions)
    axes.set_yticklabels([label for label, _, _ in rows])
    axes.set_ylim(-0.6, len(rows) - 0.4)
    axes.set_xlim(low, high)
    axes.set_xlabel("excess over the demagnetisation bound [1e-8]")
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6, prune="both"))

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=8.0,
            markerfacecolor="none",
            markeredgecolor=POPULATION,
            markeredgewidth=1.8,
            label="published and control readings",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=11.0,
            markerfacecolor=SUBJECT,
            markeredgecolor=SUBJECT,
            markeredgewidth=1.8,
            label="class arm certificate",
        ),
    ]
    figure.legend(
        handles=handles,
        frameon=False,
        fontsize=14,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.012),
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
