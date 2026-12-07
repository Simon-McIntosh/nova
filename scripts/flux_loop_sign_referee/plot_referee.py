"""Draw the referee's four delivered copies against nova's prediction.

One panel per machine, plotting the stored loop flux against the flux nova
predicts from that copy's own coils and plasma (with the landed iron solution
for WEST).  A cloud on the dashed ``stored = nova`` line agrees in frame; a
cloud on the dotted ``stored = -nova`` line is mirrored.  The blue line is the
best through-origin fit, which is the scale the receipt records.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nova.media.ink import DEFAULT_INK, trace_axes  # noqa: E402

RECEIPT = Path("scripts/flux_loop_sign_referee/receipt.json")
DESTINATION = Path(
    "docs/figures/iron-core-magnetisation/icm-flux-loop-sign-referee/loop-flux-sign.svg"
)

PULSES = {"WEST": 57410, "ITER": 130506, "AUG": 17151, "TCV": 77549}

POINT = "#929292"
REFERENCE = "#1a1a1a"
LIMIT = "#9a9a9a"
FIT = "#2b6cb0"

# The house style owns the face colour, the DPI and the despined trace
# furniture; the page sizes below are the figure table's, applied on top.
INK = DEFAULT_INK.variant(figure_dpi=100)
CANVAS_INCHES = (14.0, 7.2)
TICK_FONTSIZE = 14
LABEL_FONTSIZE = 16

_ROOT_WIDTH = re.compile(r'(<svg\b[^>]*?)\bwidth="[^"]*"')
_ROOT_HEIGHT = re.compile(r'(<svg\b[^>]*?)\bheight="[^"]*"')


def set_canvas(text, width="31.1cm", height="16cm"):
    """Return the SVG text with its root size declared in centimetres.

    The opening tag's width and height are rewritten; a tag that carries
    neither is refused rather than written back unreadable at the wrong size.
    """
    out, widths = _ROOT_WIDTH.subn(rf'\1width="{width}"', text, count=1)
    out, heights = _ROOT_HEIGHT.subn(rf'\1height="{height}"', out, count=1)
    if widths != 1 or heights != 1:
        raise ValueError(
            "SVG root carries no width/height attribute; refusing to write a "
            f"figure whose declared size is unknown (rewrote {widths} width, "
            f"{heights} height)"
        )
    return out


def panels(receipt):
    return [record for record in receipt["copies"] if record["role"] == "curated"]


def draw(record, axes):
    trace_axes(axes, INK)
    axes.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)
    predicted = np.array(record["vectors"]["total"])
    stored = np.array(record["vectors"]["stored"])
    scale = record["metrics"]["total"]["scale_through_origin"]

    axes.scatter(predicted, stored, s=14, color=POINT, alpha=0.85, zorder=4)
    low = float(min(predicted.min(), stored.min()))
    high = float(max(predicted.max(), stored.max()))
    pad = 0.08 * (high - low if high > low else 1.0)
    low, high = low - pad, high + pad
    axes.plot([low, high], [low, high], color=REFERENCE, lw=1.2, ls="--", zorder=2)
    axes.plot([low, high], [-low, -high], color=LIMIT, lw=1.2, ls=":", zorder=2)
    axes.plot([low, high], [scale * low, scale * high], color=FIT, lw=2.4, zorder=3)
    axes.set_xlim(low, high)
    axes.set_ylim(low, high)
    axes.set_xlabel("nova flux [Wb]", fontsize=LABEL_FONTSIZE)
    axes.set_ylabel("stored loop flux [Wb]", fontsize=LABEL_FONTSIZE)
    axes.set_title(
        f"{record['machine']} {PULSES[record['machine']]}  "
        f"t = {record['slice']['time_s']:.4f} s",
        loc="left",
        fontsize=TICK_FONTSIZE,
        pad=6,
    )


def place_legend(figure, handles):
    """Draw the figure-level legend inside the canvas and reserve its band.

    An anchor below the figure's top edge (``loc="upper center"`` puts the
    legend's top at the anchor) keeps every glyph inside the saved canvas.
    The legend's own extent is then measured and the axes laid out beneath it,
    so the panels stop where the legend starts instead of overlapping it.
    """
    legend = figure.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
    )
    figure.canvas.draw()
    box = legend.get_window_extent().transformed(figure.transFigure.inverted())
    figure.tight_layout(rect=(0.0, 0.0, 1.0, box.y0 - 0.01))
    return legend


def build(receipt):
    """Return the drawn figure and its legend, without saving anything."""
    chosen = sorted(panels(receipt), key=lambda record: record["machine"])
    figure, grid = plt.subplots(
        2,
        2,
        figsize=CANVAS_INCHES,
        dpi=INK.figure_dpi,
        facecolor=INK.figure_facecolor,
    )
    for record, axes in zip(chosen, grid.ravel()):
        draw(record, axes)
    handles = [
        plt.Line2D([], [], color=REFERENCE, ls="--", lw=1.2, label="stored = nova"),
        plt.Line2D([], [], color=LIMIT, ls=":", lw=1.2, label="stored = \u2212nova"),
        plt.Line2D([], [], color=FIT, lw=2.4, label="best fit through origin"),
    ]
    return figure, place_legend(figure, handles)


def main(preview=None, destination=DESTINATION):
    figure, _ = build(json.loads(RECEIPT.read_text()))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, format="svg")
    destination.write_text(set_canvas(destination.read_text()))
    print(destination)
    if preview is not None:
        figure.savefig(preview, format="png", dpi=100)
        print(preview)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
