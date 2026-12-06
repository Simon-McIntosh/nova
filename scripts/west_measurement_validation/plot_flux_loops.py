"""Draw the per-flux-loop term split at both slices from the committed receipt.

Two panels, one per slice.  Each loop's predicted flux is a stacked bar whose
segments are the terms nova can name -- the coil flux from the measured
``pf_active`` currents, the iron flux from nova's solved magnetisation, and, at
flat top, the plasma flux integrated from imas-efit's current density with
nova's Green's functions.  The measured flux is a filled square at the same
loop, so the distance between the top of the stack and the square is the
residual.  It reads only the receipt, so the figure cannot disagree with the
table.

Run::

    python -m scripts.west_measurement_validation.plot_flux_loops \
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
from matplotlib.patches import Patch
import numpy as np

from scripts.west_measurement_validation.plot_coil_gap import check, style

TERMS = {
    "coil_Wb": ("coil (measured currents)", "#2f6f9f"),
    "iron_Wb": ("iron (nova magnetisation)", "#b8327e"),
    "plasma_Wb": ("plasma (imas-efit j_phi)", "#2e8b57"),
}
MEASURED_COLOR = "#222222"
PANELS = (
    ("vacuum", "vacuum 32.000663 s"),
    ("flat_top", "flat top 38.172066 s"),
)


def load(receipt):
    """Return a complete receipt with both slices and the term columns."""
    record = json.loads(Path(receipt).read_text())
    if record.get("phase") != "complete":
        raise ValueError("the receipt is not complete")
    slices = record.get("slices")
    if not isinstance(slices, dict):
        raise ValueError("the receipt carries no slices")
    for key, _ in PANELS:
        rows = slices.get(key)
        if not isinstance(rows, dict) or not isinstance(rows.get("loops"), list):
            raise ValueError(f"the receipt carries no loops for slice {key}")
    return record


def stack(axis, positions, rows, terms, height):
    """Stack signed term segments per loop and return the handles to draw them."""
    positive = np.zeros(len(positions))
    negative = np.zeros(len(positions))
    for column, (_, colour) in terms.items():
        for k, row in enumerate(rows):
            value = float(row[column])
            if value >= 0.0:
                axis.barh(
                    positions[k],
                    value,
                    height,
                    left=positive[k],
                    color=colour,
                    linewidth=0,
                    zorder=3,
                )
                positive[k] += value
            else:
                axis.barh(
                    positions[k],
                    value,
                    height,
                    left=negative[k],
                    color=colour,
                    linewidth=0,
                    zorder=3,
                )
                negative[k] += value


def draw(record, path):
    style()
    figure, axes = plt.subplots(
        1, 2, figsize=(14.0, 7.2), layout="constrained", sharey=True
    )
    handles = []
    for axis, (key, label) in zip(axes, PANELS, strict=True):
        rows = record["slices"][key]["loops"]
        positions = np.arange(len(rows))
        terms = {
            column: definition
            for column, definition in TERMS.items()
            if column in rows[0]
        }
        stack(axis, positions, rows, terms, height=0.62)
        measured = np.array([float(row["measured_Wb"]) for row in rows])
        axis.scatter(
            measured, positions, marker="s", s=44, color=MEASURED_COLOR, zorder=6
        )
        axis.axvline(0.0, color="#555555", linewidth=1.2, zorder=2)
        axis.set_xlabel("flux [Wb]\n" + label)

    names = [row["name"] for row in record["slices"][PANELS[0][0]]["loops"]]
    axes[0].set_yticks(np.arange(len(names)), names)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("flux loop")
    for column, (name, colour) in TERMS.items():
        handles.append(Patch(facecolor=colour, linewidth=0, label=name))
    handles.append(
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markersize=6,
            color=MEASURED_COLOR,
            label="measured flux_loop/flux",
        )
    )
    figure.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    figure.savefig(path.with_suffix(".svg"))
    check(figure)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    draw(load(args.receipt), args.figure_dir / "west-flux-loop-terms")


if __name__ == "__main__":
    main()
