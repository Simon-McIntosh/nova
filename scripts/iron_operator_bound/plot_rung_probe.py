"""Plot the certificate excess of each near-pair rung beside the bound.

Reads the probe's per-arm receipts and the published certificate, and draws the
excess over the excess of the demagnetisation bound on one axis in units of
``1e-8``, with the bound itself marked.  The published reading and the patch
control are set in grey; the raised-rung reading the probe exists to measure is
the highlighted series.  A quadrature cause moves the excess down with the
rung; a defect in the near-pair term leaves it in place.

    python scripts/iron_operator_bound/plot_rung_probe.py \
        --run-dir <probe output> --published <published certify json> --output <svg>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from scripts.iron_operator_bound.figure import check_labels, style  # noqa: E402


def reading(path):
    """Return one receipt's excess over the bound, or ``None`` when absent."""
    if not Path(path).exists():
        return None
    row = json.loads(Path(path).read_text())
    if row.get("maximum") is None:
        return None
    return dict(excess=float(row["maximum"]) - 1.0)


def probe_readings(run_dir, published):
    """Return the four readings in plot order, dropping any that is absent."""
    arms = [
        ("published span rule", reading(published), "compare"),
        (
            "patch control",
            reading(run_dir / "certify-control.json"),
            "compare",
        ),
        (
            "pairs at 128",
            reading(run_dir / "certify-rung128.json"),
            "measured",
        ),
        (
            "pairs at 256",
            reading(run_dir / "certify-rung256.json"),
            "top",
        ),
    ]
    return [entry for entry in arms if entry[1] is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path)
    args = parser.parse_args()

    arms = probe_readings(args.run_dir, args.published)
    if not arms:
        raise SystemExit("no certificate receipt to plot")

    style()
    feature = "#2e8b57"
    grey = "#929292"
    bound = "#52514e"
    scale = 1.0e-8
    values = [row["excess"] / scale for _, row, _ in arms]
    raised = [row["excess"] for _, row, role in arms if role != "compare"]
    low = min(0.0, min(values)) - 0.7
    high = max(values) * 1.18 + 0.3

    figure, axes = plt.subplots(figsize=(14.0, 7.2))
    figure.subplots_adjust(left=0.175, right=0.975, top=0.94, bottom=0.115)
    positions = list(range(len(arms)))[::-1]

    for position, (_, row, role) in zip(positions, arms, strict=True):
        value = row["excess"] / scale
        axes.plot(
            [0.0, value],
            [position, position],
            color=grey,
            linewidth=0.8,
            zorder=1,
        )
        axes.plot(
            [value],
            [position],
            marker="o",
            markersize={"measured": 10, "top": 13}.get(role, 8),
            markerfacecolor=feature if role == "measured" else "none",
            markeredgecolor=feature if role != "compare" else grey,
            markeredgewidth=2.0,
            linestyle="none",
            zorder=3 if role == "measured" else 2,
        )
        axes.annotate(
            f"{value:.2f}",
            xy=(value, position),
            xytext=(14, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            color=feature if role != "compare" else "#0b0b0b",
        )
        if role == "top" and len(raised) >= 2:
            axes.annotate(
                f"{raised[-1] - raised[-2]:+.1e} vs 128",
                xy=(value, position),
                xytext=(14, -22),
                textcoords="offset points",
                va="center",
                ha="left",
                color=feature,
            )

    axes.axvline(0.0, color=bound, linewidth=1.2, linestyle=(0, (1, 3)), zorder=0)
    axes.set_yticks(positions)
    axes.set_yticklabels([label for label, _, _ in arms])
    axes.set_ylim(-0.7, len(arms) - 0.35)
    axes.set_xlim(low, high)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6, prune="both"))
    axes.set_xlabel("excess over the demagnetisation bound [1e-8]")
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)

    check_labels(figure)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    print(f"wrote {args.output}")
    if args.raster is not None:
        figure.savefig(args.raster, format="png", dpi=200)
        print(f"wrote {args.raster}")


if __name__ == "__main__":
    main()
