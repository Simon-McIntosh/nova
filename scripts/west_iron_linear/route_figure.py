"""Draw the route verdicts from a route-fit receipt.

Left panel: each route's worst coefficient and worst probe relative difference
against the existing LU route, on the ruling's two bars. Right panel: each
route's compiled live factor storage at the measured mesh and its projection to
the finer mesh, against the card. A mark past its bar or past the card is drawn
in the limit colour, so the verdict is visible without reading the numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1a1a1a"
POPULATION = "#929292"
SUBJECT = "#2f6db5"
LIMIT = "#c0392b"
CANVAS = (14.0, 7.2)


def style():
    plt.rcParams.update(
        {
            "figure.figsize": CANVAS,
            "figure.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.2,
            "axes.grid": False,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )


def mark(axis, x, value, marker, ceiling):
    axis.plot(
        x,
        max(float(value), 1e-16),
        marker=marker,
        markersize=10,
        color=LIMIT if float(value) > float(ceiling) else SUBJECT,
        zorder=3,
    )


def empty(axis, message):
    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=14,
        color=POPULATION,
    )
    axis.set_xticks([])
    axis.set_yticks([])


def agreement_panel(axis, receipt):
    routes = list(receipt["route_agreement"])
    reference = "combined"
    bars = receipt["bars"]
    if not routes:
        empty(axis, "no route met the bars")
        return []
    for index, route in enumerate(routes):
        record = receipt["route_agreement"][route]
        coefficient = float(record["coefficient_worst"])
        probe = float(np.max(record["probe_relative"]))
        mark(axis, index - 0.16, coefficient, "o", bars["coefficient"])
        mark(axis, index + 0.16, probe, "s", bars["probe"])
    axis.set_yscale("log")
    axis.set_xticks(range(len(routes)))
    axis.set_xticklabels([route + " vs " + reference for route in routes])
    axis.set_xlim(-0.6, len(routes) + 0.6)
    axis.set_ylabel("relative difference to the LU route")
    for key, name in (
        ("coefficient", "coefficient bar "),
        ("probe", "probe bar "),
    ):
        value = float(bars[key])
        axis.axhline(value, color=POPULATION, linestyle=":", linewidth=1.2)
        axis.text(
            len(routes) - 0.45,
            value * 1.6,
            name + format(value, ".0e"),
            ha="right",
            va="bottom",
            fontsize=14,
            color=POPULATION,
        )
    return [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=SUBJECT,
            markersize=10,
            label="coefficient, worst relative",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            color=SUBJECT,
            markersize=10,
            label="probe field, worst relative",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=LIMIT,
            markersize=10,
            label="past its bar",
        ),
    ]


def memory_panel(axis, receipt):
    capacity = receipt["capacity"]
    routes = [route for route in capacity if "projected" in capacity[route]]
    if not routes:
        empty(axis, "compiled capacity measured on the device host")
        return []
    card_gb = capacity[routes[0]]["projected"]["card_gb"]
    for index, route in enumerate(routes):
        entry = capacity[route]
        measured = float(entry["compiled_live_gb"])
        projected = float(entry["projected"]["live_gb"])
        mark(axis, index - 0.16, measured, "o", card_gb)
        mark(axis, index + 0.16, projected, "s", card_gb)
    axis.set_yscale("log")
    axis.set_xticks(range(len(routes)))
    axis.set_xticklabels(routes)
    axis.set_xlim(-0.6, len(routes) + 0.6)
    axis.set_ylabel("compiled live factor storage [GB]")
    axis.axhline(card_gb, color=POPULATION, linestyle=":", linewidth=1.2)
    axis.text(
        len(routes) - 0.55,
        card_gb * 0.62,
        "card " + format(card_gb, ".0f") + " GB",
        ha="right",
        va="top",
        fontsize=14,
        color=POPULATION,
    )
    return [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=SUBJECT,
            markersize=10,
            label="measured mesh",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            color=SUBJECT,
            markersize=10,
            label="projected finer mesh",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=LIMIT,
            markersize=10,
            label="past the card",
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS)
    handles = agreement_panel(left, receipt) + memory_panel(right, receipt)
    figure.legend(
        handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.99)
    )
    figure.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.11, wspace=0.22)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg")
    plt.close(figure)


if __name__ == "__main__":
    main()
