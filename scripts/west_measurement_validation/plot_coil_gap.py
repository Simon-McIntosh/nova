"""Draw the coil-side candidate figure from the committed receipt.

The figure shows, per candidate and per startup slice, the change in the
calibrated probe residual against the as-built air-core model (left) and the
best common gain with its least-squares uncertainty (right).  It reads only the
receipt, so the figure cannot disagree with the table.

Run::

    python -m scripts.west_measurement_validation.plot_coil_gap \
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

# Candidates in reading order.  ``c2_turns_arm_a`` and ``c3_extent_5of6`` are
# the as-built arm under another name, so they are not drawn twice.  The
# position, size and wall arms were evaluated on top of the plates arm, so their
# change inherits the plates row exactly; that is stated in the caption.
ORDER = [
    ("as_built", "as built"),
    ("c1_plates", "plates"),
    ("c2_turns_arm_b", "amp-turns"),
    ("c3_extent_6of6", "extent 6/6"),
    ("c4_position", "position"),
    ("c5_size", "size"),
    ("c6_wall", "wall"),
]
SLICE_COLOR = {"A": "#2f6f9f", "B": "#2e8b57"}
SLICE_LABEL = {"A": "57410, 32.000663 s", "B": "57410-fp, 32.098967 s"}


def style():
    """Apply the data-ink rules: no grid, despined, sized for the page."""
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "axes.linewidth": 1.2,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


REQUIRED_SLICES = ("A", "B")


def load(receipt):
    """Return a complete receipt, refusing one the figure cannot be drawn from."""
    record = json.loads(Path(receipt).read_text())
    if record.get("phase") == "incomplete":
        raise ValueError("the receipt is incomplete")
    slices = record.get("slices")
    if not isinstance(slices, dict):
        raise ValueError("the receipt carries no slices")
    for key in REQUIRED_SLICES:
        rows = slices.get(key)
        if not isinstance(rows, dict) or not isinstance(rows.get("candidates"), dict):
            raise ValueError(f"the receipt carries no candidates for slice {key}")
    missing = [name for name, _ in ORDER if name not in slices["A"]["candidates"]]
    if missing:
        raise ValueError(f"the receipt carries no candidate rows named {missing}")
    return record


def draw(record, path):
    style()
    slices = record["slices"]
    names = [key for key, _ in ORDER]
    labels = [label for _, label in ORDER]
    x = np.arange(len(names))
    width = 0.38
    offsets = {"A": -width / 2, "B": width / 2}

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14.0, 7.2), layout="constrained"
    )

    for key in ("A", "B"):
        rows = [slices[key]["candidates"][name] for name in names]
        left.bar(
            x + offsets[key],
            [row["change_calibrated_rms_mT"] for row in rows],
            width,
            color=SLICE_COLOR[key],
        )
    left.axhline(0.0, color="#555555", linewidth=1.0, zorder=3)
    left.set_xticks(x, labels, rotation=40, ha="right", rotation_mode="anchor")
    left.set_ylabel("change in calibrated RMS [mT]")
    left.set_xlabel("candidate")

    for key in ("A", "B"):
        rows = [slices[key]["candidates"][name] for name in names]
        right.bar(
            x + offsets[key],
            [row["gain"] for row in rows],
            width,
            color=SLICE_COLOR[key],
            yerr=[row["gain_error"] for row in rows],
            error_kw=dict(elinewidth=1.0, capsize=3.0, ecolor="#333333"),
        )
    right.set_yscale("log")
    right.axhline(0.2, color="#999999", linewidth=1.0, linestyle=":", zorder=3)
    right.set_xticks(x, labels, rotation=40, ha="right", rotation_mode="anchor")
    right.set_ylabel("best common gain [1]")
    right.set_xlabel("candidate")

    handles = [
        Patch(color=SLICE_COLOR[key], label=SLICE_LABEL[key]) for key in ("A", "B")
    ]
    handles.append(
        Line2D(
            [0], [0], color="#999999", linewidth=1.0, linestyle=":", label="gain 0.20"
        )
    )
    figure.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    figure.savefig(path.with_suffix(".svg"))
    figure.savefig(path.with_suffix(".png"), dpi=100)
    check(figure)
    plt.close(figure)


def check(figure):
    """Refuse a figure whose text runs off the canvas or overlaps."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    # A locator may place a tick outside the view; its label is not drawn and
    # its window extent lies past the canvas, so it is not a clipping finding.
    undrawn = set()
    for axis in figure.axes:
        low, high = sorted(axis.get_ylim())
        for tick in axis.get_yticklabels():
            if not low - 1e-12 <= tick.get_position()[1] <= high + 1e-12:
                undrawn.add(id(tick))
        low, high = sorted(axis.get_xlim())
        for tick in axis.get_xticklabels():
            if not low - 1e-12 <= tick.get_position()[0] <= high + 1e-12:
                undrawn.add(id(tick))
    texts = []
    for artist in figure.findobj(matplotlib.text.Text):
        if id(artist) in undrawn:
            continue
        if not artist.get_visible():
            continue
        if not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if (
            box.x0 < canvas.x0 - 0.5
            or box.y0 < canvas.y0 - 0.5
            or box.x1 > canvas.x1 + 0.5
            or box.y1 > canvas.y1 + 0.5
        ):
            raise SystemExit(f"text {artist.get_text()!r} runs off the canvas: {box}")
        texts.append((artist.get_text(), box))
    overlaps = []
    for index, (first, box) in enumerate(texts):
        for second, other in texts[index + 1 :]:
            overlap = box.intersection(box, other)
            if overlap is not None and overlap.width > 1.0 and overlap.height > 1.0:
                overlaps.append((first, second))
    if overlaps:
        raise SystemExit(f"overlapping text artists: {overlaps[:5]}")
    print("FIGURE CHECK ok: text inside canvas, no overlaps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    draw(load(args.receipt), args.figure_dir / "coil-gap-candidates")


if __name__ == "__main__":
    main()
