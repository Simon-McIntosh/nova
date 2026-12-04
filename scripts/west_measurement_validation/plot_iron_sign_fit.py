"""Draw the WEST 57410 probe arms and the fitted iron coefficient.

The figure answers one question: does the measured probe field sit nearer the
air arm or the air-plus-iron arm, and where does the fitted coefficient put the
iron response between them.  The left panel is a parity plot of the three arms
against the measurement; the right panel is the probe-by-probe residual for the
air arm and for the fitted arm, so a sign error that only some probes see
cannot be hidden by an aggregate RMS.

Usage::

    python -m scripts.west_measurement_validation.plot_iron_sign_fit \\
        --root <run>/work/sign --output docs/figures/.../west-probe-arms.svg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
import numpy as np

STYLE = Path.home() / ".config" / "matplotlib" / "stylelib" / "data-ink.mplstyle"

AIR = "#929292"
AS_BUILT = "#4d4d4d"
FITTED = "#2e8b57"
LIMIT = "#6e6e6e"


def read_receipt(path):
    with Path(path).open() as stream:
        return json.load(stream)


def load(root, mesh):
    return read_receipt(Path(root) / mesh / "receipt.json")


def style():
    plt.style.use(str(STYLE))
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.linewidth": 1.2,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "figure.figsize": (14, 7.2),
        }
    )


def parity(axis, receipt, mesh):
    vectors = receipt["vectors"]
    measured = np.array(vectors["measured"]) * 1e3
    air = np.array(vectors["air"]) * 1e3
    iron = np.array(vectors["iron"]) * 1e3
    coefficient = receipt["coefficient"]
    fitted = air + coefficient["offset"] * 1e3 + coefficient["slope"] * iron
    low = min(air.min(), measured.min()) - 1
    high = max(air.max(), measured.max()) + 1
    axis.plot([low, high], [low, high], color="0.55", lw=1.2, ls=":", zorder=1)
    axis.scatter(air, measured, s=42, color=AIR, edgecolor="none", zorder=2)
    axis.scatter(air + iron, measured, s=42, color=AS_BUILT, marker="s", zorder=3)
    axis.scatter(
        fitted,
        measured,
        s=46,
        facecolor="none",
        edgecolor=FITTED,
        linewidths=1.6,
        zorder=4,
    )
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_xlabel("modelled probe field [mT]")
    axis.set_ylabel("measured probe field [mT]")
    axis.spines[["top", "right"]].set_visible(False)
    return measured, air, fitted, coefficient


def residuals(axis, receipt):
    vectors = receipt["vectors"]
    measured = np.array(vectors["measured"]) * 1e3
    air = np.array(vectors["air"]) * 1e3
    iron = np.array(vectors["iron"]) * 1e3
    coefficient = receipt["coefficient"]
    fitted = air + coefficient["offset"] * 1e3 + coefficient["slope"] * iron
    index = np.arange(len(measured))
    axis.axhline(0.0, color="0.55", lw=1.2, ls=":", zorder=1)
    axis.scatter(index, air - measured, s=40, color=AIR, edgecolor="none", zorder=2)
    axis.scatter(
        index,
        fitted - measured,
        s=44,
        facecolor="none",
        edgecolor=FITTED,
        linewidths=1.4,
        zorder=3,
    )
    axis.set_xlabel("probe index")
    axis.set_ylabel("predicted minus measured [mT]")
    axis.spines[["top", "right"]].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mesh", default="uniform-0.08")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path, default=None)
    args = parser.parse_args()

    style()
    receipt = load(args.root, args.mesh)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14.0, 7.2), layout="constrained"
    )
    measured, air, fitted, coefficient = parity(left, receipt, args.mesh)
    residuals(right, receipt)
    left.text(
        0.03,
        0.95,
        f"c = {coefficient['slope']:+.3f} ± {coefficient['slope_error']:.3f}",
        transform=left.transAxes,
        va="top",
        fontsize=14,
        color=FITTED,
    )
    handles = [
        plt.Line2D([], [], color=AIR, marker="o", ls="none", ms=7, label="air"),
        plt.Line2D(
            [], [], color=AS_BUILT, marker="s", ls="none", ms=7, label="air + iron"
        ),
        plt.Line2D(
            [],
            [],
            color=FITTED,
            marker="o",
            ls="none",
            ms=8,
            fillstyle="none",
            markeredgewidth=1.6,
            label="air + c × iron",
        ),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    if args.raster is not None:
        figure.savefig(args.raster, format="png", dpi=200)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
