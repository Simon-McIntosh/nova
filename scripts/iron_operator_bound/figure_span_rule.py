"""Draw the bound quotient against cell aspect for the near-pair node rules.

Reads the sweep receipt written by ``span_rule.py`` (one JSON object per line)
and draws one figure with a column per strip family: the four-column strip and
the single-column strip.  The upper row shows the quotient itself; the lower row
shows the distance from the bound, |1 - q|, with filled markers for a quotient
above the bound and hollow markers for one below it.  The lower row is what
separates rules that all read at the bound on a linear scale.

    python scripts/iron_operator_bound/figure_span_rule.py \
        --receipt <run>/sweep/span-rule-sweep.jsonl \
        --receipt <run>/sweep/span-rule-sweep2.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.edge_sheet.figure import (  # noqa: E402
    HEIGHT_INCHES,
    WIDTH_INCHES,
    save_checked,
)

OUT = ROOT / "docs/figures/iron-core-magnetisation/icm-span-scaled-near-rule"

try:
    plt.style.use("data-ink")
except OSError:
    pass

NEUTRAL = "#929292"
MAIN = "#e08214"
SUBJECT = "#1f6f8b"
BREACH = "#b02a37"

# (rule key, label, colour, linestyle, width).  The delivered single count is
# the population the two repair rules are set against, so it is drawn grey; the
# ladder main carries and the span-scaled count are the comparison.
SERIES = (
    ("delivered", "single count", NEUTRAL, (0, (1, 1.8)), 2.4),
    ("ladder", "ladder (main)", MAIN, (0, (5, 1.6)), 2.6),
    ("span", "span-scaled", SUBJECT, "solid", 3.0),
)

PANELS = ("four-column", "single-column")
ASPECT_TICKS = (4, 8, 16, 32, 64, 128, 256)


def read(receipts):
    """Return {(family, geometry): {rule: {aspect: (maximum, residual)}}}.

    The single-column family is measured on two geometries: a strip eight cells
    along at every aspect (``rows``) and the fixed-length 609.6 mm strip meshed
    into eight, four, two and one cell (``fixed``).  Both are one cell across, so
    they share a panel and are separated by marker shape.
    """
    series = {}
    for path in receipts:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line.startswith('{"case"'):
                continue
            row = json.loads(line)
            if row["case"].startswith("work"):
                continue
            geometry = "fixed" if row["case"].startswith("elongated") else "rows"
            bucket = series.setdefault((row["family"], geometry), {}).setdefault(
                row["rule"], {}
            )
            bucket[round(row["median_aspect"], 6)] = (
                row["maximum"],
                row["residual"],
            )
    return series


MARKERS = {"rows": "o", "fixed": "s"}


def draw(series, path):
    figure, axes = plt.subplots(
        2, len(PANELS), figsize=(WIDTH_INCHES, HEIGHT_INCHES), sharex="col"
    )
    ceilings = [1.01, 1.01]
    for column, family in enumerate(PANELS):
        upper, lower = axes[0, column], axes[1, column]
        for geometry in ("rows", "fixed"):
            rules = series.get((family, geometry), {})
            marker = MARKERS[geometry]
            for key, _, colour, style, width in SERIES:
                points = sorted(rules.get(key, {}).items())
                if not points:
                    continue
                aspect = np.array([point[0] for point in points])
                maximum = np.array([point[1][0] for point in points])
                above = maximum > 1.0
                ceilings[column] = max(ceilings[column], float(maximum.max()))
                upper.plot(
                    aspect,
                    maximum,
                    color=colour,
                    linestyle=style,
                    linewidth=width,
                    marker=marker,
                    markersize=5.0,
                    zorder=6 if key == "span" else 4,
                )
                lower.plot(
                    aspect,
                    np.abs(1.0 - maximum),
                    color=colour,
                    linestyle=style,
                    linewidth=width,
                    marker=marker,
                    markersize=7.0,
                    markerfacecolor="white",
                    markeredgecolor=colour,
                    markeredgewidth=1.8,
                    zorder=6 if key == "span" else 4,
                )
                if above.any():
                    lower.plot(
                        aspect[above],
                        np.abs(1.0 - maximum[above]),
                        linestyle="none",
                        marker=marker,
                        markersize=7.0,
                        markerfacecolor=BREACH,
                        markeredgecolor=BREACH,
                        markeredgewidth=1.8,
                        zorder=7,
                    )
        upper.axhline(
            1.0, color="#666666", linewidth=1.2, linestyle=(0, (1, 2)), zorder=2
        )
        upper.set_yscale("log")
        upper.set_title(family.replace("-", " "), fontsize=15, color="#333333")
        upper.set_ylabel("quotient $q_{\\max}$ [1]" if column == 0 else "")
        upper.tick_params(labelbottom=False)
        lower.set_yscale("log")
        lower.set_ylabel("distance from bound $|1-q_{\\max}|$ [1]")
        lower.set_xlabel("cell aspect (span / separation) [1]")
        lower.set_yticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1])
        for axis in (upper, lower):
            axis.set_xscale("log", base=2)
            axis.set_xlim(3.6, 300.0)
            axis.set_xticks(list(ASPECT_TICKS))
            axis.set_xticklabels([str(value) for value in ASPECT_TICKS], fontsize=12)
            axis.minorticks_off()
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        ticks = [
            value
            for value in (1.0, 1.5, 2.0, 5.0, 10.0, 20.0)
            if value < ceilings[column] * 1.6
        ]
        upper.set_yticks(ticks)
        upper.set_yticklabels([f"{value:g}" for value in ticks], fontsize=12)
        upper.set_ylim(0.995, ceilings[column] * 1.6)
        lower.set_ylim(1e-9, 1e-1)

    handles = [
        Line2D(
            [],
            [],
            color=colour,
            linestyle=style,
            linewidth=width,
            marker="o",
            markersize=5.0,
            label=label,
        )
        for _, label, colour, style, width in SERIES
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            markersize=6.0,
            color="#333333",
            label="fixed-length strip",
        )
    )
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=6.0,
            markerfacecolor=BREACH,
            markeredgecolor=BREACH,
            label="above bound",
        )
    )
    figure.legend(
        handles=handles,
        frameon=False,
        fontsize=14,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.0),
    )
    figure.tight_layout(rect=(0.0, 0.075, 1.0, 1.0))
    return save_checked(
        figure,
        str(path),
        "/tmp/icm-span-rule-check.png",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    parser.add_argument(
        "--name", default="quotient-against-cell-aspect.svg", help="output file name"
    )
    args = parser.parse_args()
    series = read(args.receipt)
    OUT.mkdir(parents=True, exist_ok=True)
    path = draw(series, OUT / args.name)
    print(path)
    for (family, geometry), rules in sorted(series.items()):
        for rule, rows in sorted(rules.items()):
            for aspect, (maximum, residual) in sorted(rows.items()):
                print(
                    f"{family:14s} {geometry:6s} {rule:10s} {aspect:9.3f} "
                    f"{maximum:.10f} {residual:.1e}"
                )


if __name__ == "__main__":
    main()
