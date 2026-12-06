"""Draw the per-flux-loop term split at both slices from the committed receipt.

Two panels, one per slice.  Each loop's predicted flux is a waterfall whose
segments are the terms nova can name -- the coil flux from the measured
``pf_active`` currents, the iron flux from nova's solved magnetisation, and, at
flat top, the plasma flux integrated from imas-efit's current density with
nova's Green's functions.  The terms carry mixed signs at flat top, so they are
added in order rather than split by sign: the segments form one contiguous run
from zero to the predicted flux, and the horizontal distance between the end of
that run and the measured square is the residual.  It reads only the receipt, so
the figure cannot disagree with the table.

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
PREDICTED_COLOR = "#555555"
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


def waterfall(rows, terms):
    """Chain the signed terms per loop into one contiguous run from zero.

    Returns the run edges with shape ``(len(terms) + 1, len(rows))``: the first
    row is zero and each later row adds one term, so a loop whose terms carry
    mixed signs is drawn as a single path that may pass through zero rather
    than as two disconnected bars whose tips say nothing about the prediction.
    """
    edges = np.zeros((len(terms) + 1, len(rows)))
    for index, column in enumerate(terms):
        edges[index + 1] = edges[index] + np.array([float(row[column]) for row in rows])
    return edges


def draw_waterfall(axis, positions, rows, terms, height):
    """Draw the term waterfall and return its edges."""
    edges = waterfall(rows, terms)
    for index, (column, (_, colour)) in enumerate(terms.items(), start=1):
        widths = edges[index] - edges[index - 1]
        axis.barh(
            positions,
            widths,
            height,
            left=edges[index - 1],
            color=colour,
            linewidth=0,
            zorder=3,
        )
    return edges


def draw(record, path):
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
        edges = draw_waterfall(axis, positions, rows, terms, height=0.62)
        predicted = edges[-1]
        measured = np.array([float(row["measured_Wb"]) for row in rows])
        for k, position in enumerate(positions):
            axis.plot(
                [predicted[k], measured[k]],
                [position, position],
                color=PREDICTED_COLOR,
                linewidth=1.0,
                zorder=5,
            )
        axis.scatter(
            predicted,
            positions,
            marker="D",
            s=26,
            color=PREDICTED_COLOR,
            zorder=6,
        )
        axis.scatter(
            measured, positions, marker="s", s=44, color=MEASURED_COLOR, zorder=6
        )
        axis.axvline(0.0, color="#555555", linewidth=1.2, zorder=2)
        axis.set_xlabel("flux [Wb]\n" + label)
        audit[key] = {
            "edges": edges,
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
            color=MEASURED_COLOR,
            label="measured flux_loop/flux",
        )
    )
    figure.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    figure.savefig(path.with_suffix(".svg"))
    check(figure)
    plt.close(figure)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    record = load(args.receipt)
    audit = draw(record, args.figure_dir / "west-flux-loop-terms")
    for key, _ in PANELS:
        recorded = np.array(
            [float(row["predicted_Wb"]) for row in record["slices"][key]["loops"]]
        )
        if not np.allclose(audit[key]["predicted"], recorded, rtol=0.0, atol=1e-9):
            raise SystemExit(f"drawn prediction disagrees with the receipt at {key}")


if __name__ == "__main__":
    main()
