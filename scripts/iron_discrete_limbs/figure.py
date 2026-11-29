"""Draw the discrete-limb comparison from a measurement record.

Panel a is the resolved midplane iron field behind a limb and between two
limbs, panel b the toroidal average's vertical component against the
axisymmetric limb field on the 2 % band the criterion names. Every mark is
named by a legend above its panel, so no text is drawn over the data, and the
figure is checked by the label check the certificate panels already use.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nova.media.ink import DEFAULT_INK, trace_axes  # noqa: E402
from scripts.prototypes.certificate_rows_remeasure.certificate_panel import (  # noqa: E402
    check_labels,
)

BEHIND = "#1f78b8"
BETWEEN = "#929292"
MIDPLANE = "#1f78b8"
OFF_MIDPLANE = "#7b4fa8"
LIMIT = "#929292"
BAND = 0.02


def draw(path, target):
    """Write the two-panel comparison from the record at ``path``."""
    record = json.loads((Path(path) / "summary.json").read_text())
    radius = np.array(record["resolved"]["radius"])
    behind = np.array(record["resolved"]["behind"]["iron_magnitude_T"]) * 1e3
    between = np.array(record["resolved"]["between"]["iron_magnitude_T"]) * 1e3
    edge = record["limb"]["bounds"][2]

    style = DEFAULT_INK.variant(label_fontsize=14)
    figure, (left, right) = plt.subplots(1, 2, figsize=(14.0, 6.0), dpi=100)
    figure.set_facecolor("white")

    trace_axes(left, style)
    left.plot(
        radius, behind, color=BEHIND, linewidth=3.0, zorder=3, label="behind a limb"
    )
    left.plot(radius, between, color=BETWEEN, linewidth=2.6, label="between limbs")
    left.axvline(edge, color=LIMIT, linewidth=1.2, linestyle=":", label="limb box edge")
    left.set_yscale("log")
    left.set_xlim(radius[0] - 0.2, radius[-1] + 1.8)
    left.set_ylim(0.08, 30.0)
    # Decade ticks alone: a log axis's minor labels crowd the left margin and
    # read as a column through the canvas edge on this canvas.
    left.set_yticks([0.1, 1.0, 10.0])
    left.set_yticklabels(["0.1", "1", "10"])
    left.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    left.set_xlabel(r"$R$ [m]", fontsize=16)
    left.set_ylabel(r"midplane iron $|B|$ [mT]", fontsize=16)
    left.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=14,
    )

    trace_axes(right, style)
    average_radius = np.array(record["average_radius_m"])
    series = (
        ("0.000", MIDPLANE, r"$Z=0$"),
        ("0.600", OFF_MIDPLANE, r"$Z=0.6$ m"),
    )
    for sample, color, name in series:
        sample_height = record["average"]["height_samples"][sample]
        percent = 100.0 * np.array(sample_height["vertical_relative_difference"])
        right.plot(average_radius, percent, color=color, linewidth=2.6, label=name)
    right.axhline(
        100.0 * BAND,
        color=LIMIT,
        linewidth=1.2,
        linestyle=":",
        label="2 % band",
    )
    right.axhline(-100.0 * BAND, color=LIMIT, linewidth=1.2, linestyle=":")
    right.axhline(0.0, color=LIMIT, linewidth=1.0)
    right.axvline(edge, color=LIMIT, linewidth=1.2, linestyle=":")
    right.set_xlim(average_radius[0] - 0.1, average_radius[-1] + 2.6)
    # A fresh locator on each axis, so no tick survives from the range the
    # axes carried before these limits were set. ``prune`` drops the ticks a
    # locator places just outside the view, whose labels otherwise draw
    # clipped at the canvas edge.
    right.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, prune="both"))
    right.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, prune="both"))
    left.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, prune="both"))
    right.set_xlabel(r"$R$ [m]", fontsize=16)
    right.set_ylabel("vertical difference [%]", fontsize=16)
    right.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=14,
    )

    # The legends sit above the panels, so reserve the top of the canvas for
    # them before the panels are laid out.
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    check_labels(figure)
    figure.savefig(target, format="svg")
    plt.close(figure)
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    draw(arguments.record, arguments.output)


if __name__ == "__main__":
    main()
