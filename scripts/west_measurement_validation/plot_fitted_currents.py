"""Draw the fitted-current figure from the committed receipt.

Two panels.  Left: the ratio of each coil's fitted current to its measured
current, which shows how far imas-efit's solver moved every coil (two coils even
reverse sign).  Right: the probe field predicted by nova's air-core model
against the measured field, for the fitted-current arm and for the as-read
currents, with the identity line.  It reads only the receipt, so the figure
cannot disagree with the table.

Run::

    python -m scripts.west_measurement_validation.plot_fitted_currents \
        --receipt <path> --figure-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.west_measurement_validation.plot_coil_gap import check, style

FITTED_COLOR = "#2f6f9f"
AS_READ_COLOR = "#929292"
REVERSED_COLOR = "#b8327e"
COIL_ORDER = ["A", "Bh", "Bb", "Dh", "Db", "Eh", "Eb", "Fh", "Fb"]
DIVERTOR_LABEL = {"top": "divertor top (4)", "bottom": "divertor bottom (4)"}
ARMS = {
    "as_read": ("as read", AS_READ_COLOR),
    "fitted_divertor_arm_group_mean": ("fitted currents", FITTED_COLOR),
}


def load(receipt):
    """Return a complete receipt, refusing one the figure cannot be drawn from."""
    record = json.loads(Path(receipt).read_text())
    if record.get("phase") != "complete":
        raise ValueError("the receipt is not complete")
    arms = record.get("arms")
    if not isinstance(arms, dict) or not set(ARMS).issubset(arms):
        raise ValueError("the receipt carries no fitted-current arms")
    ratio = record.get("ratio_by_coil")
    if not isinstance(ratio, dict) or not isinstance(record.get("divertor"), dict):
        raise ValueError("the receipt carries no per-coil ratios")
    return record


def ratio_rows(record):
    """Return ``(labels, ratios, colours)`` for the per-coil ratio panel."""
    labels, ratios, colours = [], [], []
    for name in COIL_ORDER:
        value = float(record["ratio_by_coil"][name]["ratio"])
        labels.append(name)
        ratios.append(value)
        colours.append(REVERSED_COLOR if value < 0.0 else FITTED_COLOR)
    for group in ("top", "bottom"):
        value = float(record["divertor"][group]["fitted_mean_A"]) / float(
            record["divertor"][group]["measured_A"]
        )
        labels.append(DIVERTOR_LABEL[group])
        ratios.append(value)
        colours.append(REVERSED_COLOR if value < 0.0 else FITTED_COLOR)
    return labels, ratios, colours


def draw(record, path):
    style()
    figure, (ratio_axis, field_axis) = plt.subplots(
        1, 2, figsize=(14.0, 7.2), layout="constrained"
    )

    labels, ratios, colours = ratio_rows(record)
    positions = np.arange(len(labels))
    ratio_axis.barh(positions, ratios, color=colours, height=0.6, zorder=3)
    ratio_axis.axvline(0.0, color="#555555", linewidth=1.2, zorder=2)
    ratio_axis.axvline(1.0, color="#666666", linewidth=1.2, linestyle=":", zorder=2)
    ratio_axis.set_yticks(positions, labels)
    ratio_axis.invert_yaxis()
    ratio_axis.set_xlabel("fitted / measured current [1]")
    for position, value in zip(positions, ratios, strict=True):
        offset = 0.06 if value >= 0.0 else -0.06
        ratio_axis.text(
            value + offset,
            position,
            f"{value:+.2f}",
            va="center",
            ha="left" if value >= 0.0 else "right",
            fontsize=12,
        )
    ratio_axis.set_xlim(min(ratios) - 0.55, max(ratios) + 0.55)

    handles = [
        Line2D([0], [0], color="#666666", linewidth=1.2, linestyle=":", label="unity"),
        Line2D(
            [0],
            [0],
            color=REVERSED_COLOR,
            linewidth=3.0,
            label="reversed relative to measured",
        ),
    ]
    for key, (label, colour) in ARMS.items():
        arm = record["arms"][key]
        measured = np.asarray(arm["measured_T"], float) * 1e3
        predicted = np.asarray(arm["prediction_T"], float) * 1e3
        field_axis.scatter(
            measured, predicted, s=16, color=colour, alpha=0.8, zorder=3, linewidths=0
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=colour,
                linewidth=3.0,
                linestyle="none",
                marker="o",
                markersize=5,
                label=(
                    f"{label} (gain {arm['gain']:.3f} "
                    f"+- {arm['gain_error']:.3f})"
                ),
            )
        )
    limit = [
        np.asarray(record["arms"]["as_read"]["measured_T"], float).min() * 1e3,
        np.asarray(record["arms"]["as_read"]["prediction_T"], float).max() * 1e3,
    ]
    field_axis.plot(
        limit, limit, color="#666666", linewidth=1.2, linestyle=":", zorder=2
    )
    handles.append(
        Line2D(
            [0], [0], color="#666666", linewidth=1.2, linestyle=":", label="identity"
        )
    )
    field_axis.set_xlabel("measured probe field [mT]")
    field_axis.set_ylabel("modelled probe field [mT]")
    figure.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
    figure.savefig(path.with_suffix(".svg"))
    check(figure)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    draw(load(args.receipt), args.figure_dir / "fitted-currents")


if __name__ == "__main__":
    main()