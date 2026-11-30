"""Draw the bound record: quotient against aspect, and the rung counts.

Run from the repository root; the three figures are written under
``docs/figures/iron-core-magnetisation/icm-elongated-cell-volume-rule``.  Every
number is the measured quotient of the record, so the figures are reproducible
from this file alone.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.edge_sheet.figure import (  # noqa: E402
    HEIGHT_INCHES,
    WIDTH_INCHES,
    save_checked,
)

OUT = ROOT / "docs/figures/iron-core-magnetisation/icm-elongated-cell-volume-rule"

try:
    plt.style.use("data-ink")
except OSError:
    pass

SUBJECT = "#1f6f8b"
BREACH = "#b02a37"
NEUTRAL = "#929292"

# Single-column strip: one cell across, 609.6 mm long, eight, four, two and one
# cell along.  Delivered is the single-node-count rule, repaired is the ladder.
SINGLE_ASPECT = [16.256, 32.512, 65.024, 130.048]
SINGLE_DELIVERED = [1.0014477835, 1.1027321536, 2.2305076986, 8.1629430298]
SINGLE_LADDER = [0.9999998026, 0.999999603, 0.9999992598, 0.9965837308]

# Four-column strip and single-column strip, five rules each, in aspect order.
FOUR_ASPECT = [4.0, 6.0, 8.128, 10.0, 12.0, 16.256, 32.512, 65.024, 130.048]
FOUR = {
    "single order 24": [
        0.99999999,
        0.999999986,
        1.0000000012,
        1.0000003114,
        1.0000033128,
        1.0026517047,
        1.1633257563,
        3.0462377139,
        13.9096964946,
    ],
    "ladder": [
        0.99999999,
        0.999999986,
        1.0000000012,
        1.0000003114,
        1.0000158978,
        1.0000001403,
        1.0000281998,
        1.0000412217,
        1.0008837858,
    ],
    "uniform 32": [
        0.99999999,
        0.999999986,
        0.9999999893,
        0.9999999784,
        1.0000000651,
        1.0000078306,
        1.0410830119,
        1.8155294564,
        7.4523853446,
    ],
    "uniform 48": [
        0.99999999,
        0.999999986,
        0.9999999893,
        0.9999999732,
        0.9999999668,
        0.9999999791,
        1.0030987239,
        1.1707482629,
        3.1099045615,
    ],
    "uniform 64": [
        0.99999999,
        0.999999986,
        0.9999999893,
        0.9999999732,
        0.9999999667,
        0.9999999766,
        1.0001057051,
        1.0429047614,
        1.8373259593,
    ],
}
SINGLE = {
    "single order 24": SINGLE_DELIVERED,
    "ladder": SINGLE_LADDER,
    "uniform 32": [0.9999999402, 1.0254691262, 1.5027406038, 4.7022879001],
    "uniform 48": [0.999999947, 1.0011982565, 1.1068486149, 2.2636667697],
    "uniform 64": [0.999999947, 0.9999660254, 1.0260726627, 1.5119686986],
}
SERIES = [
    ("single order 24", NEUTRAL, (0, (4, 2))),
    ("ladder", SUBJECT, "solid"),
    ("uniform 32", "#8fc7a8", (0, (1, 1.6))),
    ("uniform 48", "#4f9d6f", (0, (5, 1.5))),
    ("uniform 64", "#1f6f43", (0, (1, 1))),
]

RUNGS = [24, 32, 48, 64, 96, 128, 192, 256]
PAIRS = [76054, 108, 78, 36, 20, 24, 28, 64]


def strip_bound():
    """Quotient on the single-column strip, and the ladder's margin below one."""
    aspect = np.array(SINGLE_ASPECT)
    delivered = np.array(SINGLE_DELIVERED)
    repaired = np.array(SINGLE_LADDER)
    margin = 1.0 - repaired

    figure, (upper, lower) = plt.subplots(
        2, 1, figsize=(WIDTH_INCHES, HEIGHT_INCHES), height_ratios=(1.4, 1)
    )
    upper.axhline(1.0, color=NEUTRAL, linestyle=":", linewidth=1.2, zorder=1)
    upper.plot(
        aspect, delivered, "o-", color=BREACH, linewidth=2.6, markersize=8, zorder=3
    )
    upper.plot(
        aspect, repaired, "o-", color=SUBJECT, linewidth=3.0, markersize=8, zorder=4
    )
    upper.annotate(
        "delivered rule",
        xy=(aspect[-1], delivered[-1]),
        xytext=(-10, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=BREACH,
        fontsize=14,
    )
    upper.annotate(
        "repaired rule",
        xy=(aspect[-1], repaired[-1]),
        xytext=(-8, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=SUBJECT,
        fontsize=14,
    )
    upper.annotate(
        "bound",
        xy=(aspect[1], 1.0),
        xytext=(-4, -18),
        textcoords="offset points",
        ha="right",
        color="#555555",
        fontsize=14,
    )
    upper.set_ylabel("quotient $q_{\\max}$ [1]", fontsize=16)
    upper.set_xscale("log", base=2)
    upper.set_xlim(aspect[0] / 1.35, aspect[-1] * 1.25)
    upper.set_ylim(0.99, delivered.max() * 1.08)
    upper.tick_params(labelsize=14)
    upper.tick_params(labelbottom=False)

    lower.plot(
        aspect, margin, "o-", color=SUBJECT, linewidth=2.6, markersize=8, zorder=3
    )
    for index, (value, x) in enumerate(zip(margin, aspect)):
        lower.annotate(
            f"{value:.1e}",
            xy=(x, value),
            xytext=(0, -22 if index % 2 else 10),
            textcoords="offset points",
            ha="center",
            color=SUBJECT,
            fontsize=14,
        )
    lower.set_ylabel("repaired margin $1-q_{\\max}$ [1]", fontsize=16)
    lower.set_xlabel("cell aspect (span / separation) [1]", fontsize=16)
    lower.set_yscale("log")
    lower.set_xscale("log", base=2)
    lower.set_xticks(aspect)
    lower.set_xticklabels([f"{value:.0f}" for value in aspect])
    lower.set_xlim(aspect[0] / 1.35, aspect[-1] * 1.25)
    lower.set_ylim(margin.min() / 3.0, margin.max() * 6.0)
    lower.set_yticks([1e-6, 1e-5, 1e-4, 1e-3])
    lower.set_yticklabels(["$10^{-6}$", "$10^{-5}$", "$10^{-4}$", "$10^{-3}$"])
    lower.minorticks_off()
    lower.tick_params(labelsize=14)

    for axis in (upper, lower):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.tight_layout()
    return save_checked(
        figure,
        str(OUT / "quotient-against-cell-aspect.svg"),
        "/tmp/icm-strip-check.png",
    )


def uniform_bound():
    """Quotient on both strip families for the single order, ladder and uniforms.

    The y-label is plain text: mathtext's superscript transport symbol renders
    as a detached glyph in the SVG backend.
    """
    figure, axes = plt.subplots(
        1, 2, figsize=(WIDTH_INCHES, HEIGHT_INCHES), sharey=True
    )
    for axis, aspect, values, title in (
        (axes[0], FOUR_ASPECT, FOUR, "four columns"),
        (axes[1], SINGLE_ASPECT, SINGLE, "one column"),
    ):
        for label, colour, style in SERIES:
            axis.plot(
                np.asarray(aspect),
                np.asarray(values[label]),
                color=colour,
                linewidth=3.0 if label == "ladder" else 2.4,
                linestyle=style,
                marker="o",
                markersize=4.0,
                zorder=5 if label == "ladder" else 3,
            )
        axis.axhline(
            1.0, color="#666666", linewidth=1.2, linestyle=(0, (1, 2)), zorder=2
        )
        axis.set_yscale("log")
        axis.set_xscale("log", base=2)
        axis.minorticks_off()
        axis.set_xlabel("cell aspect", fontsize=16)
        axis.set_title(title, fontsize=16)
        axis.tick_params(labelsize=14)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylabel("quotient  xᵀEx / μ₀xᵀHx [1]", fontsize=16)
    axes[0].set_yticks([1.0, 1.2, 1.5, 2.0, 4.0, 8.0])
    axes[0].set_yticklabels(["1", "1.2", "1.5", "2", "4", "8"])
    axes[0].set_ylim(0.95, 16.0)
    for axis in axes:
        axis.set_xlim(3.6, 150.0)
        axis.set_xticks([4.0, 6.0, 8.0, 13.0, 33.0, 65.0, 130.0])
        axis.set_xticklabels(["4", "6", "8", "13", "33", "65", "130"])
    handles = [
        plt.Line2D(
            [],
            [],
            color=colour,
            linewidth=3.0 if label == "ladder" else 2.4,
            linestyle=style,
            label=label,
        )
        for label, colour, style in SERIES
    ]
    handles.append(
        plt.Line2D(
            [], [], color="#666666", linewidth=1.2, linestyle=(0, (1, 2)), label="bound"
        )
    )
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=6,
        frameon=False,
        fontsize=14,
        bbox_to_anchor=(0.5, 0.99),
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    return save_checked(
        figure,
        str(OUT / "quotient-uniform-against-aspect.svg"),
        "/tmp/icm-uniform-check.png",
    )


def rung_counts():
    """Near-pair counts by rung; counts labelled because the axis is logarithmic."""
    figure, axis = plt.subplots(figsize=(WIDTH_INCHES, 5.0))
    colours = [NEUTRAL] + [SUBJECT] * (len(RUNGS) - 1)
    axis.set_yscale("log")
    bars = axis.bar(range(len(RUNGS)), PAIRS, color=colours, width=0.66, zorder=3)
    for index, (bar, value) in enumerate(zip(bars, PAIRS)):
        axis.annotate(
            f"{value:,}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="#333333" if index else NEUTRAL,
            fontsize=14,
        )
    axis.set_xticks(range(len(RUNGS)))
    axis.set_xticklabels([str(rung) for rung in RUNGS])
    axis.set_xlabel("quadrature nodes on a regular-near pair", fontsize=16)
    axis.set_ylabel("near pairs [count]", fontsize=16)
    axis.set_ylim(10, 2.0e5)
    axis.set_yticks([10, 100, 1000, 10000, 100000])
    axis.set_yticklabels(["10", "100", "1,000", "10,000", "100,000"])
    axis.minorticks_off()
    axis.set_xlim(-0.7, len(RUNGS) - 0.3)
    axis.tick_params(labelsize=14)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    figure.tight_layout()
    return save_checked(
        figure,
        str(OUT / "near-pair-nodes-compact-shell.svg"),
        "/tmp/icm-rungs-check.png",
    )


def main():
    for name, texts in (
        ("strip", strip_bound()),
        ("uniform", uniform_bound()),
        ("rungs", rung_counts()),
    ):
        print(name, len(texts))


if __name__ == "__main__":
    main()
