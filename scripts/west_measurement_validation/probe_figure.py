"""Draw the WEST 57410 probe fit for the air and iron arms.

The figure exists to show where the misfit lives rather than only how large it
is: one panel puts the modelled field against the measured field for both arms,
and the other puts each probe's residual against its height, so a half-by-half
structure is visible.

The iron values are read from a sensitivity receipt, which stores every
variant's per-probe contribution; the air values are recomputed here from the
same inputs the measurement uses.  A probe whose toroidal component is set is
excluded, as in the measurement, because it carries no poloidal field
information.

::

    python -m scripts.west_measurement_validation.probe_figure \
        --receipt .audit/sens/uniform-0.08-titan/receipt.json \
        --output docs/figures/iron-core-magnetisation/icm-west-input-audit/probe-fit.svg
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

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

assert jax.config.jax_enable_x64

from scripts.west_measurement_validation import inputs, measure  # noqa: E402

STYLE = Path.home() / ".config" / "matplotlib" / "stylelib" / "data-ink.mplstyle"

IRON = "#2e8b57"
NEUTRAL = "#929292"
LIMIT = "#6e6e6e"

MILLI = 1e3


def nominal_iron(receipt_path):
    """Return the shipped-table iron contribution to each probe, in tesla."""
    record = json.loads(receipt_path.read_text())
    for row in record["variants"]:
        if row.get("name") == "nominal" and "iron_probe_values" in row:
            return np.array(row["iron_probe_values"], dtype=float)
    raise SystemExit(f"no solved nominal variant in {receipt_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--raster",
        type=Path,
        default=None,
        help="write a PNG copy here, for looking at the figure before committing",
    )
    args = parser.parse_args()

    plt.style.use(str(STYLE))

    diagnostics = inputs.diagnostics()
    filaments = inputs.filaments()
    points = measure.probe_points(diagnostics)
    selected = [probe for probe in diagnostics["probes"] if not probe["toroidal"]]
    measured = np.array([probe["measured"] for probe in selected])
    height = np.array([probe["height"] for probe in selected])

    air = measure.project(inputs.evaluate(points, filaments), diagnostics)
    iron = nominal_iron(args.receipt)
    calibration = measure.affine(air, measured)
    air_fit = measure.mapped(air, calibration)
    iron_fit = measure.mapped(air + iron, calibration)

    figure, (scatter_axis, residual_axis) = plt.subplots(
        1, 2, figsize=(14.0, 7.2), layout="constrained"
    )

    low = measured.min() * MILLI
    high = measured.max() * MILLI
    padding = 0.06 * (high - low)
    drawing = (low - padding, high + padding)

    scatter_axis.plot(
        drawing,
        drawing,
        color=LIMIT,
        linestyle=(0, (4, 3)),
        linewidth=1.2,
        zorder=1,
    )
    scatter_axis.plot(
        measured * MILLI, air * MILLI, "o", markersize=4.0, color=NEUTRAL, zorder=2
    )
    scatter_axis.plot(
        measured * MILLI,
        (air + iron) * MILLI,
        "o",
        markersize=5.0,
        markerfacecolor="none",
        markeredgecolor=IRON,
        markeredgewidth=1.4,
        zorder=3,
    )
    scatter_axis.set_xlim(drawing)
    scatter_axis.set_ylim(drawing)
    scatter_axis.set_xlabel("measured field [mT]")
    scatter_axis.set_ylabel("modelled field [mT]")

    order = np.argsort(height)
    residual_axis.axhline(0.0, color=LIMIT, linestyle=(0, (2, 4)), linewidth=1.2)
    residual_axis.plot(
        height[order],
        (measured - air_fit)[order] * MILLI,
        "o",
        markersize=4.0,
        color=NEUTRAL,
        zorder=2,
    )
    residual_axis.plot(
        height[order],
        (measured - iron_fit)[order] * MILLI,
        "o",
        markersize=5.0,
        markerfacecolor="none",
        markeredgecolor=IRON,
        markeredgewidth=1.4,
        zorder=3,
    )
    residual_axis.set_xlabel("probe height [m]")
    residual_axis.set_ylabel("measured minus modelled [mT]")

    for axis in (scatter_axis, residual_axis):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(False)

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=5,
            color=NEUTRAL,
            label="air arm",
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
            label="iron arm",
        ),
        Line2D(
            [],
            [],
            color=LIMIT,
            linewidth=1.2,
            linestyle=(0, (4, 3)),
            label="identity",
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
