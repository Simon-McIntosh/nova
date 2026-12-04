"""Draw the measured probe field against the air and air-plus-iron arms.

Two panels compare the same 55 poloidal probes under the data-dictionary
projection and under the harness's former plus-sign projection, so the effect
of the convention is read as a shift of the points away from the identity line.
Each panel plots the modelled field against the measured field for the air arm
and for the air-plus-iron arm, from a ``rescore_projection`` receipt.

::

    python -m scripts.west_measurement_validation.projection_figure \
        --receipt <rescore.json> \
        --output docs/figures/iron-core-magnetisation/icm-west-dd-projection/\
probe-fit-projection.svg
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

from nova.media.ink import trace_axes  # noqa: E402

STYLE = Path.home() / ".config" / "matplotlib" / "stylelib" / "data-ink.mplstyle"

IRON = "#2e8b57"
NEUTRAL = "#929292"
LIMIT = "#6e6e6e"

MILLI = 1e3


def extent(arms, measured):
    """Return the square limits that hold every arm and the measurement."""
    air = np.asarray(arms["air"]) * MILLI
    iron = (np.asarray(arms["air"]) + np.asarray(arms["iron"])) * MILLI
    target = np.asarray(measured) * MILLI
    return np.array(
        [
            min(target.min(), air.min(), iron.min()),
            max(target.max(), air.max(), iron.max()),
        ]
    )


def panel(axis, arms, measured, title, drawing):
    """Draw one projection's air and air-plus-iron scatter against the identity."""
    air = np.asarray(arms["air"]) * MILLI
    iron = (np.asarray(arms["air"]) + np.asarray(arms["iron"])) * MILLI
    target = np.asarray(measured) * MILLI
    axis.plot(
        drawing, drawing, color=LIMIT, linestyle=(0, (2, 4)), linewidth=1.2, zorder=1
    )
    axis.plot(
        target,
        air,
        "o",
        markersize=4.0,
        color=NEUTRAL,
        zorder=2,
    )
    axis.plot(
        target,
        iron,
        "o",
        markersize=5.0,
        markerfacecolor="none",
        markeredgecolor=IRON,
        markeredgewidth=1.4,
        zorder=3,
    )
    axis.set_xlim(drawing)
    axis.set_ylim(drawing)
    axis.set_xlabel("measured field [mT]")
    axis.set_ylabel("modelled field [mT]")
    axis.set_title(title, fontsize=14)
    trace_axes(axis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path, default=None)
    args = parser.parse_args()

    plt.style.use(str(STYLE))
    record = json.loads(args.receipt.read_text())
    measured = record["measured_probe_values"]

    figure, axes = plt.subplots(1, 2, figsize=(14, 7.2), layout="constrained")
    extents = np.array(
        [
            extent(record["probe_arms"][key], measured)
            for key in ("dictionary", "non_dictionary")
        ]
    )
    drawing = np.array([extents[:, 0].min(), extents[:, 1].max()])
    panel(
        axes[0],
        record["probe_arms"]["dictionary"],
        measured,
        "data-dictionary projection",
        drawing,
    )
    panel(
        axes[1],
        record["probe_arms"]["non_dictionary"],
        measured,
        "former plus-sign projection",
        drawing,
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=5,
            color=NEUTRAL,
            label="air",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=6,
            markerfacecolor="none",
            markeredgecolor=IRON,
            markeredgewidth=1.4,
            label="air + iron",
        ),
        Line2D(
            [], [], color=LIMIT, linewidth=1.2, linestyle=(0, (2, 4)), label="identity"
        ),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    print(f"wrote {args.output}")
    if args.raster is not None:
        figure.savefig(args.raster, format="png", dpi=200)
        print(f"wrote {args.raster}")


if __name__ == "__main__":
    main()
