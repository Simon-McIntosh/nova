"""Draw the per-flux-loop term split at both slices from the committed receipt.

Two panels, one per slice.  Each loop carries its terms as separate thin bars,
one per term -- the coil flux from the measured ``pf_active`` currents, the iron
flux from nova's solved magnetisation, and, at flat top, the plasma flux
integrated from imas-efit's current density with nova's Green's functions.  The
terms are never stacked, because at flat top their signs are mixed and a stack
would either split into disconnected pieces or let one term cover another; each
bar is measured from zero, so a reader reads every term and the sum separately.
Below the bars, at the same row, a diamond marks the predicted total and an open
square the measured flux, joined by a connector whose length is the residual.  It
reads only the receipt, so the figure cannot disagree with the table.

The two panels keep separate x scales because their flux ranges differ by about
a factor of four; the caption says so.  The figure is written through the shared
checked-save path, so the clipped-label and text-overlap checks run on every
save.

Run::

    python -m scripts.west_measurement_validation.plot_flux_loops \
        --receipt <path> --figure-dir <dir> [--raster <png>]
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

from scripts.edge_sheet.figure import save_checked
from scripts.west_measurement_validation.plot_coil_gap import style

TERMS = {
    "coil_Wb": ("coil (measured currents)", "#2f6f9f"),
    "iron_Wb": ("iron (nova magnetisation)", "#b8327e"),
    "plasma_Wb": ("plasma (imas-efit j_phi)", "#2e8b57"),
}
MEASURED_COLOR = "#222222"
PREDICTED_COLOR = "#555555"
PANELS = (
    ("vacuum", "vacuum 32.000663 s"),
    ("flat_top", "flat top 38.172066 s"),
)
BAR_HEIGHT = 0.11
MARK_OFFSET = -0.3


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


def term_offsets(count):
    """Return one distinct y offset per term, kept inside half a row."""
    spacing = 0.12
    offsets = tuple((count - 1 - 2 * index) * spacing / 2 for index in range(count))
    assert len(set(offsets)) == count
    assert max(abs(offset) for offset in offsets) < 0.2
    return offsets


def predicted_flux(rows, terms):
    """Return each loop's predicted flux, the sum of its term columns."""
    return np.array(
        [sum(float(row[column]) for column in terms) for row in rows],
    )


def draw(record, path, raster=None):
    """Draw both panels and return the prediction level each loop was drawn at."""
    style()
    figure, axes = plt.subplots(
        1, 2, figsize=(14.0, 7.2), layout="constrained", sharey=True
    )
    handles = []
    audit = {}
    for axis, (key, label) in zip(axes, PANELS, strict=True):
        rows = record["slices"][key]["loops"]
        positions = np.arange(len(rows))
        terms = {
            column: definition
            for column, definition in TERMS.items()
            if column in rows[0]
        }
        for (column, (_, colour)), offset in zip(
            terms.items(), term_offsets(len(terms)), strict=True
        ):
            axis.barh(
                positions + offset,
                [float(row[column]) for row in rows],
                BAR_HEIGHT,
                color=colour,
                linewidth=0,
                zorder=3,
            )
        predicted = predicted_flux(rows, terms)
        measured = np.array([float(row["measured_Wb"]) for row in rows])
        marks = positions + MARK_OFFSET
        for k in range(len(rows)):
            axis.plot(
                [predicted[k], measured[k]],
                [marks[k], marks[k]],
                color=PREDICTED_COLOR,
                linewidth=1.0,
                zorder=5,
            )
        axis.scatter(
            predicted,
            marks,
            marker="D",
            s=26,
            color=PREDICTED_COLOR,
            zorder=7,
        )
        axis.scatter(
            measured,
            marks,
            marker="s",
            s=120,
            facecolors="white",
            edgecolors="none",
            zorder=6,
        )
        axis.scatter(
            measured,
            marks,
            marker="s",
            s=66,
            facecolors="none",
            edgecolors=MEASURED_COLOR,
            linewidths=1.5,
            zorder=7,
        )
        axis.axvline(0.0, color="#555555", linewidth=1.2, zorder=2)
        axis.set_xlabel("flux [Wb]\n" + label)
        audit[key] = {
            "predicted": predicted,
            "terms": list(terms),
        }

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
            marker="D",
            linestyle="none",
            markersize=5,
            color=PREDICTED_COLOR,
            label="predicted total",
        )
    )
    handles.append(
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markersize=6,
            markerfacecolor="none",
            markeredgecolor=MEASURED_COLOR,
            markeredgewidth=1.5,
            color=MEASURED_COLOR,
            label="measured flux_loop/flux",
        )
    )
    figure.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    save_checked(
        figure,
        str(path.with_suffix(".svg")),
        str(raster) if raster is not None else None,
    )
    plt.close(figure)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--raster", type=Path, default=None)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    record = load(args.receipt)
    audit = draw(record, args.figure_dir / "west-flux-loop-terms", args.raster)
    for key, _ in PANELS:
        recorded = np.array(
            [float(row["predicted_Wb"]) for row in record["slices"][key]["loops"]]
        )
        if not np.allclose(audit[key]["predicted"], recorded, rtol=0.0, atol=1e-9):
            raise SystemExit(f"drawn prediction disagrees with the receipt at {key}")


if __name__ == "__main__":
    main()
