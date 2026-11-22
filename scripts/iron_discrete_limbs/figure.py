"""Draw the discrete-limb comparison from a measurement record.

Panel a is the resolved midplane iron field behind a limb and between two
limbs, panel b the toroidal average's vertical component against the
axisymmetric limb field on the 2 % band the criterion names.
"""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nova.media.ink import DEFAULT_INK, trace_axes  # noqa: E402

BEHIND = "#1f78b8"
BETWEEN = "#929292"
MIDPLANE = "#1f78b8"
OFF_MIDPLANE = "#7b4fa8"
LIMIT = "#929292"
BAND = 0.02


def _texts(axes):
    """Yield every text artist a reader has to be able to read."""
    for item in itertools.chain(
        axes.texts, axes.get_xticklabels(), axes.get_yticklabels()
    ):
        if item.get_text():
            yield item
    yield from (axes.xaxis.label, axes.yaxis.label)


def verify(figure, panels):
    """Refuse to write a figure whose text leaves the canvas or overlaps."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    boxes = []
    for panel in panels:
        for item in _texts(panel):
            box = item.get_window_extent(renderer)
            if not canvas.contains(box.x0, box.y0) or not canvas.contains(
                box.x1, box.y1
            ):
                raise ValueError(f"text {item.get_text()!r} leaves the canvas")
            boxes.append((item.get_text(), box))
    for (first, one), (second, other) in itertools.combinations(boxes, 2):
        if one.overlaps(other):
            raise ValueError(f"text {first!r} overlaps {second!r}")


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
    left.plot(radius, behind, color=BEHIND, linewidth=3.0, zorder=3)
    left.plot(radius, between, color=BETWEEN, linewidth=2.6)
    left.axvline(edge, color=LIMIT, linewidth=1.2, linestyle=":")
    left.set_yscale("log")
    left.set_xlim(radius[0] - 0.2, radius[-1] + 1.8)
    left.set_ylim(0.08, 30.0)
    left.set_xlabel(r"$R$ [m]", fontsize=16)
    left.set_ylabel(r"midplane iron $|B|$ [mT]", fontsize=16)
    for name, column in (("behind", behind), ("between", between)):
        left.annotate(
            name,
            xy=(radius[-1], column[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=BEHIND if name == "behind" else BETWEEN,
            fontsize=14,
            va="center",
        )
    left.annotate(
        "limb box edge",
        xy=(edge, 0.09),
        xytext=(4, 0),
        textcoords="offset points",
        color=LIMIT,
        fontsize=14,
        va="bottom",
    )

    trace_axes(right, style)
    average_radius = np.array(record["average"]["average_radius_m"])
    for sample, color, name in (
        ("0.000", MIDPLANE, r"$Z=0$"),
        ("0.600", OFF_MIDPLANE, r"$Z=0.6$ m"),
    ):
        sample_height = record["average"]["height_samples"][sample]
        ratio = np.array(sample_height["discrete_vertical_T"]) / np.array(
            sample_height["axisymmetric_vertical_T"]
        )
        right.plot(average_radius, ratio, color=color, linewidth=2.6)
        right.annotate(
            name,
            xy=(average_radius[-1], ratio[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=color,
            fontsize=14,
            va="center",
        )
    for level in (1.0 - BAND, 1.0 + BAND):
        right.axhline(level, color=LIMIT, linewidth=1.2, linestyle=":")
    right.annotate(
        "2 % band",
        xy=(average_radius[1], 1.0 + BAND),
        xytext=(0, 4),
        textcoords="offset points",
        color=LIMIT,
        fontsize=14,
        va="bottom",
    )
    right.set_xlim(average_radius[0] - 0.1, average_radius[-1] + 2.6)
    right.set_xlabel(r"$R$ [m]", fontsize=16)
    right.set_ylabel("discrete / axisymmetric vertical", fontsize=16)

    figure.tight_layout()
    verify(figure, (left, right))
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
