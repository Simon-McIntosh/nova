"""Draw every declared row's distance against the two locked bounds.

The receipt a scoring run writes carries one row per declared MAST arm and
DIII-D frame, with the closed-boundary symmetric RMS where a predicted boundary
exists and the polished saddle distance where the solve reached a saddle.  This
draws those two quantities on one canvas, each against the bound the gate
applies, so a reader sees which rows carry a value and which bound is crossed.

Rows that carry no value for a quantity are absent from that panel rather than
plotted at a substituted height: the caption states how many, because the gate
excludes them and fails closed on the exclusion rather than on a magnitude.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.text

from nova.media.ink import DEFAULT_INK, trace_axes

POPULATION = "#929292"
OVER_LIMIT = "#c62828"
BOUND = "#4d4d4d"

LABEL_SIZE = 16
TICK_SIZE = 14
MARKER_SIZE = 7
BOUND_WIDTH = 1.2


def _rows(receipt: dict) -> list[tuple[str, dict, str]]:
    rows: list[tuple[str, dict, str]] = []
    for row in receipt["mast"]["rows"]:
        identity = row["identity"]
        name = f"{identity['shot']}/{identity['slice_index']} {identity['arm']}"
        rows.append(("MAST", row, name))
    for row in receipt["diiid"]["rows"]:
        rows.append(("DIII-D", row, f"frame {row['identity']['frame']}"))
    return rows


def _panel(
    axes,
    rows: list[tuple[str, dict, str]],
    key: str,
    bound: float,
    quantity: str,
    style,
):
    trace_axes(axes, style)
    positions = [
        index
        for index, (_machine, row, _name) in enumerate(rows, start=1)
        if isinstance(row.get(key), (int, float))
    ]
    values = [float(rows[index - 1][1][key]) for index in positions]
    over = [value > bound for value in values]

    axes.scatter(
        [position for position, flag in zip(positions, over) if not flag],
        [value for value, flag in zip(values, over) if not flag],
        s=MARKER_SIZE**2,
        color=POPULATION,
        linewidths=0,
        zorder=3,
    )
    axes.scatter(
        [position for position, flag in zip(positions, over) if flag],
        [value for value, flag in zip(values, over) if flag],
        s=MARKER_SIZE**2,
        color=OVER_LIMIT,
        linewidths=0,
        zorder=4,
    )

    axes.set_yscale("log")
    low = min(values + [bound]) / 2.5
    high = max(values + [bound]) * 1.8
    axes.set_ylim(low, high)
    # A log locator keeps the decades just outside the view, and their labels
    # are drawn outside the axes and clip against the canvas, so the ticks are
    # restricted to the decades the view actually spans.
    axes.set_yticks([tick for tick in axes.get_yticks() if low <= tick <= high])
    axes.set_xlim(0, len(rows) + 1)
    axes.set_ylabel(quantity, fontsize=LABEL_SIZE)
    axes.set_xlabel("declared row", fontsize=LABEL_SIZE)
    axes.axhline(bound, linestyle=":", linewidth=BOUND_WIDTH, color=BOUND, zorder=2)
    axes.text(
        len(rows) + 0.8,
        bound * 1.1,
        f"bound {bound:g} m",
        fontsize=TICK_SIZE,
        color=BOUND,
        ha="right",
        va="bottom",
    )
    for position, value, flag in zip(positions, values, over):
        if not flag:
            continue
        axes.annotate(
            rows[position - 1][2],
            xy=(position, value),
            xytext=(position - 0.4, value * 1.6),
            fontsize=TICK_SIZE,
            color=OVER_LIMIT,
            ha="right",
            va="bottom",
        )
    return len(values), sum(over)


def _text_issues(figure) -> list[str]:
    """Name every text artist outside the canvas or overlapping another."""

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    width, height = (value * figure.dpi for value in figure.get_size_inches())
    boxes: list[tuple[str, object]] = []
    issues: list[str] = []
    for text in figure.findobj(matplotlib.text.Text):
        if not text.get_visible() or not str(text.get_text()).strip():
            continue
        box = text.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        if (
            box.x0 < -0.5
            or box.y0 < -0.5
            or box.x1 > width + 0.5
            or box.y1 > height + 0.5
        ):
            issues.append(f"outside canvas: {text.get_text()!r}")
        boxes.append((str(text.get_text()), box))
    for first in range(len(boxes)):
        for second in range(first + 1, len(boxes)):
            if boxes[first][1].overlaps(boxes[second][1]):
                issues.append(f"overlap: {boxes[first][0]!r} / {boxes[second][0]!r}")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=100)
    arguments = parser.parse_args()

    receipt = json.loads(arguments.receipt.read_text())
    thresholds = receipt["thresholds"]
    rows = _rows(receipt)
    style = DEFAULT_INK

    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 7.2), dpi=arguments.dpi)
    figure.patch.set_facecolor("white")

    rms_count, rms_over = _panel(
        left,
        rows,
        "closed_boundary_symmetric_rms_m",
        thresholds["closed_boundary_symmetric_rms_maximum_inclusive_m"],
        "closed-boundary symmetric RMS [m]",
        style,
    )
    saddle_count, saddle_over = _panel(
        right,
        rows,
        "saddle_distance_m",
        thresholds["declared_row_saddle_distance_maximum_inclusive_m"],
        "saddle to nearest EFIT X [m]",
        style,
    )
    figure.tight_layout()

    issues = _text_issues(figure)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    if issues:
        for issue in issues:
            print(issue)
        raise SystemExit(1)
    figure.savefig(arguments.output, format="svg")
    print(
        json.dumps(
            {
                "output": str(arguments.output),
                "declared_rows": len(rows),
                "rms_rows": rms_count,
                "rms_rows_over_bound": rms_over,
                "saddle_rows": saddle_count,
                "saddle_rows_over_bound": saddle_over,
                "text_issues": issues,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
