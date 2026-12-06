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
import matplotlib.ticker as ticker  # noqa: E402
import numpy as np  # noqa: E402

from scripts.iron_linear_magnetisation.figure import save_figure  # noqa: E402

INK = "#1a1a1a"
POPULATION = "#929292"
SUBJECT = "#2f6db5"
LIMIT = "#c0392b"
CANVAS = (14.0, 7.2)


def style():
    """Apply the shared sheet; the canvas and its text check are the owner's."""
    plt.style.use(
        Path(__file__).parents[1]
        / "magnetisation_high_permeability"
        / "data-ink.mplstyle"
    )
    plt.rcParams.update({"svg.fonttype": "none"})


def mark_colour(value, ceiling):
    """The colour a value's mark carries: the limit colour past the ceiling."""
    return LIMIT if float(value) > float(ceiling) else SUBJECT


def mark(axis, x, value, marker, ceiling):
    axis.plot(
        x,
        max(float(value), 1e-16),
        marker=marker,
        markersize=10,
        color=mark_colour(value, ceiling),
        zorder=3,
    )


def marker_handles(axis, groups, limit_label):
    """Frameless legend entries naming each marker's category and the colour."""
    handles = [
        Line2D(
            [],
            [],
            linestyle="",
            marker=marker,
            markersize=10,
            color=SUBJECT,
            label=label,
        )
        for label, marker in groups
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=10,
            color=LIMIT,
            label=limit_label,
        )
    )
    axis.legend(
        handles=handles,
        loc="upper right",
        ncol=len(handles),
        frameon=False,
        fontsize=13,
        handletextpad=0.4,
        columnspacing=1.0,
        borderaxespad=0.4,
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
                color=mark_colour(coefficient, bars["coefficient"]),
                va="bottom",
            )
            axis.annotate(
                "probe field",
                (index + 0.16, probe),
                xytext=(10, -6),
                textcoords="offset points",
                fontsize=14,
                color=mark_colour(probe, bars["probe"]),
                va="top",
            )
    axis.set_yscale("log")
    axis.set_xticks(range(len(routes)))
    axis.set_xticklabels(routes)
    axis.set_xlim(-0.6, len(routes) + 0.35)
    axis.set_ylim(8e-15, 2e-10)
    decades = [1e-14, 1e-13, 1e-12, 1e-11, 1e-10]
    axis.yaxis.set_major_locator(ticker.FixedLocator(decades))
    axis.yaxis.set_major_formatter(
        ticker.FixedFormatter(
            [rf"$10^{{{int(np.log10(value))}}}$" for value in decades]
        )
    )
    axis.yaxis.set_minor_locator(ticker.NullLocator())
    axis.set_ylabel("relative difference to the combined LU route")
    marker_handles(
        axis,
        [("coefficient", "o"), ("probe field", "s")],
        "past the ruling bar",
    )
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
                color=mark_colour(measured, card_gb),
                va="top",
            )
            axis.annotate(
                "projected 8/40",
                (index + 0.16, projected),
                xytext=(10, 6),
                textcoords="offset points",
                fontsize=14,
                color=mark_colour(projected, card_gb),
                va="bottom",
            )
    axis.set_yscale("log")
    axis.set_xticks(range(len(routes)))
    axis.set_xticklabels(routes)
    axis.set_xlim(-0.6, len(routes) + 0.35)
    axis.set_ylim(2.4e1, 2.4e2)
    gigabytes = [30, 40, 50, 60, 80, 100, 150, 200]
    axis.yaxis.set_major_locator(ticker.FixedLocator(gigabytes))
    axis.yaxis.set_major_formatter(
        ticker.FixedFormatter([f"{value:g}" for value in gigabytes])
    )
    axis.yaxis.set_minor_locator(ticker.NullLocator())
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
    parser.add_argument("--png", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS)
    agreement_panel(left, receipt)
    memory_panel(right, receipt)
    figure.subplots_adjust(left=0.07, right=0.985, top=0.96, bottom=0.11, wspace=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.png.parent.mkdir(parents=True, exist_ok=True)
    names = save_figure(figure, args.output, args.png)
    print(f"checked {len(names)} text artists; {args.output}")
    plt.close(figure)


if __name__ == "__main__":
    main()
