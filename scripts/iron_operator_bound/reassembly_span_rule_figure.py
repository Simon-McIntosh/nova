"""Plot the graded 16/80 quotient for the three near-pair rules.

Each assembly's largest metric-weighted quotient is read as its excess over the
bound on a symmetric-log axis, so the original operator at two and a half parts
in a hundred, the elongation ladder at three parts in a hundred thousand and the
span-scaled assembly at whatever it reads are all visible against one zero. The
planted control on the span-scaled operator is an open mark, because it tests
the instrument rather than the operator.

The span-scaled reading is taken from the certificate when one is present: the
Cholesky factorization decides the bound and inverse iteration through the
factor returns the quotient to near machine precision, so its bar is its own
residual rather than the monitored solve's much wider interval.

    python scripts/iron_operator_bound/reassembly_span_rule_figure.py \
        --old <dir> --ladder <dir> --new <dir> \
        --figure docs/figures/.../three-rules.svg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

from scripts.iron_operator_bound.figure import check_labels, style  # noqa: E402

BOUND = 1.0
SUBJECT = "#3b6ea5"
LADDER = "#5b7fa6"
PRIOR = "#929292"
CONTROL = "#1d1d1d"


def receipt(directory, name):
    """Return one receipt as a dictionary, or None when it is absent."""
    path = directory / name
    return json.loads(path.read_text()) if path.exists() else None


def bound_panel(axis, rows):
    """Draw each rule's largest quotient as its excess over the bound.

    The marker is the Rayleigh quotient, a lower bound on the largest
    eigenvalue; the bar runs from it to the quotient plus the eigen-residual,
    which bounds how far above the marker the true value can sit. A bar that
    reaches past zero is a reading the solve has not yet separated from the
    bound itself.
    """
    names = [name for name, _, _, _, _ in rows]
    values = np.asarray([value for _, value, _, _, _ in rows])
    excess = values - BOUND
    position = np.arange(len(rows))
    scale = max(float(np.max(np.abs(excess))), 1e-12)
    axis.set_xscale("symlog", linthresh=min(1e-8, scale), linscale=0.6)
    axis.set_xlim(-0.02 * scale, 6.0 * scale)
    decade = int(np.floor(np.log10(scale)))
    steps = [10.0**power for power in (decade, decade - 2, decade - 4, decade - 6)]
    ticks = sorted({0.0} | {step for step in steps if step >= 1e-9})
    axis.set_xticks(ticks)
    axis.xaxis.set_minor_locator(NullLocator())

    def tick_label(tick):
        if tick == 0.0:
            return "0"
        return "$10^{%d}$" % int(round(np.log10(abs(tick))))

    axis.set_xticklabels([tick_label(tick) for tick in ticks])
    axis.axvline(0.0, color=CONTROL, linewidth=1.2, linestyle=":", zorder=1)
    for index, offset, row in zip(position, excess, rows):
        _, _, residual, colour, marker = row
        face = colour if marker == "o" else "none"
        if residual is not None and np.isfinite(residual):
            axis.plot(
                [offset, offset + residual],
                [index, index],
                color=colour,
                linewidth=2.2,
                solid_capstyle="butt",
                zorder=2,
            )
        axis.plot(
            [offset],
            [index],
            marker=marker,
            markersize=10,
            markerfacecolor=face,
            markeredgecolor=colour,
            markeredgewidth=1.4,
            linestyle="none",
            zorder=3,
        )
        axis.text(
            offset,
            index - 0.24,
            f"{offset:+.2e}",
            ha="center",
            va="bottom",
            fontsize=13,
            color=colour,
        )
    axis.set_yticks(position)
    axis.set_yticklabels(names)
    axis.set_ylim(len(rows) - 0.55, -0.9)
    axis.set_xlabel("largest $x^{T}QGx\\,/\\,(\\mu_0\\,x^{T}Qx)$ minus the bound")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--ladder", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    style()
    rows = []
    original = receipt(args.old, "bound-graded-16-80.json")
    ladder = receipt(args.ladder, "bound-graded-16-80.json")
    # The certificate settles the span-scaled quotient where the monitored
    # solve's residual cannot, so it is the reading drawn when it exists.
    span = receipt(args.new, "certify-graded-16-80.json")
    if span is None:
        span = receipt(args.new, "bound-graded-16-80.json")
    control = receipt(args.new, "control-graded-16-80.json")
    if original is not None:
        rows.append(
            (
                "original",
                float(original["maximum"]),
                float(original["eigen_residual"]),
                PRIOR,
                "o",
            )
        )
    if ladder is not None:
        rows.append(
            (
                "elongation ladder",
                float(ladder["maximum"]),
                float(ladder["eigen_residual"]),
                LADDER,
                "o",
            )
        )
    if span is not None:
        rows.append(
            (
                "span-scaled",
                float(span["maximum"]),
                float(span["eigen_residual"]),
                SUBJECT,
                "o",
            )
        )
    if control is not None:
        rows.append(
            (
                "planted control",
                float(control["maximum"]),
                float(control["eigen_residual"]),
                CONTROL,
                "s",
            )
        )
    figure, axis = plt.subplots(figsize=(14, 7.2))
    bound_panel(axis, rows)
    figure.tight_layout()
    check_labels(figure)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure.with_suffix(".svg"))
    print(args.figure.with_suffix(".svg"))


if __name__ == "__main__":
    main()