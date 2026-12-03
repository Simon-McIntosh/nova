"""Plot the graded operator's bound before and after the near-pair reassembly.

The left panel reads each assembly's largest metric-weighted quotient as an
excess over the bound, so a change from one part in forty to one part in a
million is visible on one axis.  The right panel maps the cells carrying the
reassembled operator's witness over the iron cross-section with its boundary
drawn, so the region the excess sits on is visible rather than only tabulated.
Passing ``--ladder`` adds a third operator to the comparison, and
``--panel quotient`` writes the quotient panel alone, which is what the
figure comparing the three near-pair rules uses.

    python scripts/iron_operator_bound/reassembly_figure.py --old <dir> \
        --new <dir> --figure <docs/figures/.../operator-bound.svg>
    python scripts/iron_operator_bound/reassembly_figure.py --old <dir> \
        --ladder <dir> --new <dir> --panel quotient \
        --figure <docs/figures/.../three-rules.svg>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

from nova.jax.config import configure_dtypes  # noqa: E402

configure_dtypes()

from nova.biot import magnetisation as iron  # noqa: E402
from scripts.iron_operator_bound.figure import check_labels, style  # noqa: E402

BOUND = 1.0
SUBJECT = "#3b6ea5"
LADDER = "#5b7fa6"
PRIOR = "#929292"
PRIOR_LABEL = "#666666"
LABEL = "#333333"
CONTROL = "#1d1d1d"
SHARE = 0.01


@dataclass(frozen=True)
class Series:
    """One operator's reading in the quotient panel."""

    name: str
    value: float
    colour: str
    marker: str = "o"


def receipt(directory, name):
    """Return one receipt as a dictionary, or None when it is absent."""
    path = directory / name
    return json.loads(path.read_text()) if path.exists() else None


def bound_panel(axis, series):
    """Draw each assembly's largest quotient as its excess over the bound.

    The axis is symmetric-log so a reading one part in forty above the bound and
    one part in a hundred million above it are both legible against the same
    zero.  Each series carries its own colour and marker, the planted controls
    are open marks because they test the instrument rather than the operator,
    and every value label is drawn in a neutral dark that reads at better than
    4.5:1 on white: the marks carry the series identity, the words only have to
    be legible.
    """
    names = [row.name for row in series]
    excess = np.asarray([row.value - BOUND for row in series])
    position = np.arange(len(series))
    scale = max(float(np.max(np.abs(excess))), 1e-12)
    linthresh = min(1e-9, scale)
    axis.set_xscale("symlog", linthresh=linthresh, linscale=0.6)
    # Every reading lies above the bound, so the axis opens just left of zero
    # rather than spending half its width on an empty negative half.
    axis.set_xlim(-0.5 * linthresh, 1.25 * scale)
    decade = int(np.floor(np.log10(scale)))
    steps = [10.0**power for power in (decade, decade - 2, decade - 4, decade - 6)]
    ticks = sorted({0.0} | {step for step in steps if step >= 1e-9})
    axis.set_xticks(ticks)
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xticklabels(
        [
            "0" if tick == 0.0 else f"$10^{{{int(round(np.log10(abs(tick))))}}}$"
            for tick in ticks
        ]
    )
    axis.axvline(0.0, color=CONTROL, linewidth=1.2, linestyle=":", zorder=1)
    for index, offset, row in zip(position, excess, series):
        face = row.colour if row.marker == "o" else "none"
        axis.plot(
            [offset],
            [index],
            marker=row.marker,
            markersize=10,
            markerfacecolor=face,
            markeredgecolor=row.colour,
            markeredgewidth=1.4,
            linestyle="none",
            zorder=3,
        )
        axis.text(
            offset,
            index - 0.22,
            f"{offset:+.2e}",
            ha="center",
            va="bottom",
            fontsize=13,
            color=LABEL,
        )
    axis.set_yticks(position)
    axis.set_yticklabels(names)
    axis.set_xlabel("largest $x^{T}QGx\\;/\\;(\\mu_0\\;x^{T}Qx)$ minus the bound")
    axis.set_ylim(len(series) - 0.55, -0.9)


def bound_series(old, new):
    """Return the before-and-after series for one reassembly comparison."""
    series = []
    prior = receipt(old, "bound-graded-16-80.json")
    after = receipt(new, "bound-graded-16-80.json")
    control = receipt(new, "control-graded-16-80.json")
    if prior is not None:
        series.append(Series("before the rule", float(prior["maximum"]), PRIOR))
    if after is not None:
        series.append(Series("after the rule", float(after["maximum"]), SUBJECT))
    if control is not None:
        series.append(
            Series(
                "planted control",
                float(control["maximum"]),
                CONTROL,
                marker="s",
            )
        )
    return series


def rule_series(old, ladder, new):
    """Return the three near-pair rules' readings and their planted control.

    The span-scaled quotient is taken from the certificate when one is present:
    the Cholesky factorization decides the bound and inverse iteration through
    the factor returns the quotient to near machine precision, where the
    monitored solve's residual cannot settle it. The control is an open mark
    because it tests the instrument rather than the operator.
    """
    readings = [
        (receipt(old, "bound-graded-16-80.json"), "original", PRIOR, "o"),
        (
            receipt(ladder, "bound-graded-16-80.json"),
            "elongation ladder",
            LADDER,
            "o",
        ),
        (
            receipt(new, "certify-graded-16-80.json")
            or receipt(new, "bound-graded-16-80.json"),
            "span-scaled",
            SUBJECT,
            "o",
        ),
        (
            receipt(new, "control-graded-16-80.json"),
            "planted control",
            CONTROL,
            "s",
        ),
    ]
    return [
        Series(name, float(row["maximum"]), colour, marker)
        for row, name, colour, marker in readings
        if row is not None
    ]


def witness_panel(axis, new, inputs):
    """Draw the cells carrying the reassembled witness on the iron section."""
    from scripts.iron_operator_bound.persisted import cell_size

    size = cell_size("graded-16-80", inputs)
    mesh = iron._mesh(inputs["region"], size)
    polygons = [np.asarray(polygon) for polygon in mesh.polygons]
    axis.add_collection(
        PolyCollection(
            polygons,
            facecolors=PRIOR,
            edgecolors="none",
            linewidths=0.0,
            zorder=1,
        )
    )
    row = receipt(new, "localise-graded-16-80.json")
    carrying = 0
    anchor = label = None
    if row is not None:
        cells = row["localisation"]["cells"]
        index = np.asarray([entry["cell"] for entry in cells], dtype=int)
        share = np.abs(np.asarray([entry["share"] for entry in cells]))
        keep = share >= SHARE
        index, share = index[keep], share[keep]
        if len(index):
            carrying_polygons = [polygons[cell] for cell in index]
            axis.add_collection(
                PolyCollection(
                    carrying_polygons,
                    facecolors=SUBJECT,
                    edgecolors=SUBJECT,
                    linewidths=2.4,
                    zorder=4,
                )
            )
        carrying = int(len(index))
        if len(index):
            centroids = np.asarray(mesh.centroids)[index]
            anchor = centroids.mean(axis=0)
            label = "witness carriers\n80 mm by 7.1 mm cells"
    region = inputs["region"]
    parts = [region] if region.geom_type == "Polygon" else list(region.geoms)
    for part in parts:
        for ring in [part.exterior, *part.interiors]:
            coordinates = np.asarray(ring.coords)
            axis.plot(
                coordinates[:, 0],
                coordinates[:, 1],
                color="#1d1d1d",
                linewidth=1.0,
                zorder=3,
            )
    axis.autoscale_view()
    axis.set_aspect("equal")
    axis.set_axis_off()
    if anchor is not None:
        bounds = axis.get_ylim()
        fraction = (anchor[1] - bounds[0]) / (bounds[1] - bounds[0])
        axis.annotate(
            label,
            xy=anchor,
            xycoords="data",
            xytext=(0.50, fraction),
            textcoords="axes fraction",
            color=SUBJECT,
            fontsize=14,
            va="center",
            ha="center",
            arrowprops={"arrowstyle": "-", "color": SUBJECT, "linewidth": 0.9},
            zorder=6,
        )
    return carrying


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument(
        "--ladder",
        type=Path,
        help="second operator compared against --old and --new",
    )
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument(
        "--panel",
        choices=("both", "quotient"),
        default="both",
        help="draw the witness map beside the quotient panel, or the quotient alone",
    )
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    style()
    series = (
        rule_series(args.old, args.ladder, args.new)
        if args.ladder is not None
        else bound_series(args.old, args.new)
    )
    if args.panel == "quotient":
        figure, axis = plt.subplots(figsize=(14, 7.2))
        bound_panel(axis, series)
    else:
        from scripts.iron_graded_refinement.measure import west_inputs

        inputs = west_inputs()
        figure, (left, right) = plt.subplots(1, 2, figsize=(14, 7.2))
        bound_panel(left, series)
        carrying = witness_panel(right, args.new, inputs)
        print(f"{carrying} cells carry at least {SHARE:.0%} of the witness")
    figure.tight_layout()
    check_labels(figure)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure.with_suffix(".svg"))
    print(args.figure.with_suffix(".svg"))


if __name__ == "__main__":
    main()
