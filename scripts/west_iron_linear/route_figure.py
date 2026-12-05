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
    bars = receipt["bars"]
    if not routes:
        empty(axis, "no route met the bars")
        return
    for index, route in enumerate(routes):
        record = receipt["route_agreement"][route]
        coefficient = float(record["coefficient_worst"])
        probe = float(np.max(record["probe_relative"]))
        mark(axis, index - 0.16, coefficient, "o", bars["coefficient"])
        mark(axis, index + 0.16, probe, "s", bars["probe"])
        if index == 0:
            axis.annotate(
                "coefficient",
                (index - 0.16, coefficient),
                xytext=(10, 6),
                textcoords="offset points",
                fontsize=14,
                color=SUBJECT,
                va="bottom",
            )
            axis.annotate(
                "probe field",
                (index + 0.16, probe),
                xytext=(10, -6),
                textcoords="offset points",
                fontsize=14,
                color=SUBJECT,
                va="top",
            )
    axis.set_yscale("log")
    axis.set_xticks(range(len(routes)))
    axis.set_xticklabels(routes)
    axis.set_xlim(-0.6, len(routes) + 0.35)
    axis.set_ylim(8e-15, 2e-10)
    axis.set_ylabel("relative difference to the combined LU route")
    for key, name in (
        ("coefficient", "coefficient bar "),
        ("probe", "probe bar "),
    ):
        value = float(bars[key])
        axis.axhline(value, color=POPULATION, linestyle=":", linewidth=1.2)
        axis.text(
            -0.55,
            value * 1.35,
            name + format(value, ".0e"),
            ha="left",
            va="bottom",
            fontsize=14,
            color=POPULATION,
        )


def memory_panel(axis, receipt):
    capacity = receipt["capacity"]
    routes = [route for route in capacity if "projected" in capacity[route]]
    if not routes:
        empty(axis, "compiled capacity measured on the device host")
        return
    card_gb = capacity[routes[0]]["projected"]["card_gb"]
    for index, route in enumerate(routes):
        entry = capacity[route]
        measured = float(entry["compiled_live_gb"])
        projected = float(entry["projected"]["live_gb"])
        mark(axis, index - 0.16, measured, "o", card_gb)
        mark(axis, index + 0.16, projected, "s", card_gb)
        if index == 0:
            axis.annotate(
                "measured 16/80",
                (index - 0.16, measured),
                xytext=(10, -16),
                textcoords="offset points",
                fontsize=14,
                color=SUBJECT,
                va="top",
            )
            axis.annotate(
                "projected 8/40",
                (index + 0.16, projected),
                xytext=(10, 6),
                textcoords="offset points",
                fontsize=14,
                color=SUBJECT,
                va="bottom",
            )
    axis.set_yscale("log")
    axis.set_xticks(range(len(routes)))
    axis.set_xticklabels(routes)
    axis.set_xlim(-0.6, len(routes) + 0.35)
    axis.set_ylim(2.4e1, 3.4e2)
    axis.set_ylabel("compiled live factor storage [GB]")
    axis.axhline(card_gb, color=POPULATION, linestyle=":", linewidth=1.2)
    axis.text(
        -0.55,
        card_gb * 0.80,
        "card " + format(card_gb, ".0f") + " GB",
        ha="left",
        va="top",
        fontsize=14,
        color=POPULATION,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS)
    agreement_panel(left, receipt)
    memory_panel(right, receipt)
    figure.subplots_adjust(left=0.07, right=0.985, top=0.96, bottom=0.11, wspace=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg")
    plt.close(figure)


if __name__ == "__main__":
    main()
