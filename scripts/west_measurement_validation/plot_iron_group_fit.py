"""Draw the iron coefficient each coil group asks of the WEST probes.

One point per coil group with its fitted uncertainty, against the two values a
sign question cares about: minus one (the iron field is inverted) and plus one
(the solved iron is applied as built).  The calibrated arm holds the air
amplitude at the gain the air arm alone asks for on the probes; the freed arm
lets the fit choose the amplitude, so the pair shows how much of a group's
coefficient is set by the air arm's amplitude rather than by the iron.

The divertor's iron field is 0.83 mT rms against 20.9 mT for the total, so its
coefficient is an order of magnitude larger than the other groups' and carries
its own panel and scale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = Path.home() / ".config" / "matplotlib" / "stylelib" / "data-ink.mplstyle"
SUBJECT = "#2e8b57"
SECOND = "#929292"
REFERENCE = "#6e6e6e"
LABEL = {
    "solenoid": "central\nsolenoid",
    "other": "other PF",
    "divertor": "divertor",
}


def load(path):
    with path.open() as stream:
        record = json.load(stream)
    if record.get("phase") != "complete":
        raise SystemExit(f"{path} is not complete")
    return record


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


def draw(axis, record, group, position):
    meshes = record["groups"]["meshes"]
    style_series = (
        (
            "uniform-0.04",
            "calibrated",
            SUBJECT,
            True,
            -0.16,
            "o",
            "40 mm, air calibrated",
        ),
        ("uniform-0.08", "calibrated", SECOND, True, 0.0, "D", "80 mm, air calibrated"),
        (
            "uniform-0.04",
            "gain_fitted",
            SUBJECT,
            False,
            0.16,
            "o",
            "40 mm, air gain freed",
        ),
    )
    for mesh, key, colour, filled, offset, marker, label in style_series:
        if mesh not in meshes or group not in meshes[mesh]["coefficients"]:
            continue
        if key == "calibrated":
            row = record["groups"]["calibrated_gain"][mesh]["groups"][group]
        else:
            row = meshes[mesh]["coefficients"][group][key]
        axis.errorbar(
            [row["slope"]],
            [position + offset],
            xerr=[row["slope_error"]],
            fmt=marker,
            ms=9,
            mfc=colour if filled else "none",
            mec=colour,
            ecolor=colour,
            elinewidth=1.4,
            capsize=0,
            ls="none",
            label=label,
            zorder=3,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path, default=None)
    args = parser.parse_args()

    record = load(args.receipt)

    style()
    figure, (left, right) = plt.subplots(
        1, 2, sharey=True, layout="constrained", width_ratios=(3, 1.15)
    )
    order = ["divertor", "other", "solenoid"]
    positions = list(range(len(order)))
    for group, position in zip(order[1:], positions[1:]):
        draw(left, record, group, position)
    for value, text in ((-1.0, "inverted iron"), (1.0, "iron as built")):
        left.axvline(value, color=REFERENCE, lw=1.2, ls=":", zorder=1)
        left.text(
            value,
            1.01,
            text,
            transform=left.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=14,
            color=REFERENCE,
        )
    left.axvline(0.0, color="0.82", lw=1.0, zorder=1)
    left.set_xlim(-2.4, 2.4)
    left.set_xticks([-2, -1, 0, 1, 2])
    left.set_yticks(positions, [LABEL[group] for group in order])
    left.set_ylim(-0.6, len(order) - 0.4)
    left.set_xlabel("coefficient on the group's iron field")
    left.spines[["top", "right"]].set_visible(False)

    draw(right, record, "divertor", 0)
    right.axvline(1.0, color=REFERENCE, lw=1.2, ls=":", zorder=1)
    right.text(
        1.0,
        1.01,
        "as built",
        transform=right.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=14,
        color=REFERENCE,
    )
    right.set_xlim(-2.0, 55.0)
    right.set_xlabel("divertor coefficient")
    right.spines[["top", "right"]].set_visible(False)

    handles, names = left.get_legend_handles_labels()
    unique = dict(zip(names, handles))
    figure.legend(
        handles=list(unique.values()),
        labels=list(unique),
        loc="outside upper left",
        ncols=3,
        frameon=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    if args.raster is not None:
        figure.savefig(args.raster, format="png", dpi=200)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
