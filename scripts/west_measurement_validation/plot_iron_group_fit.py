"""Draw the iron coefficient each coil group asks of the WEST probes.

One point per coil group with its fitted uncertainty, against the two values a
sign question cares about: minus one (the iron field is inverted) and plus one
(the solved iron is applied as built).  The as-built fit keeps the air arm at
its modelled amplitude; the gain-fitted arm frees the coil response, so the
pair shows how much of a group's coefficient is the air arm's amplitude.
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
ORDER = ("solenoid", "divertor", "other")
LABEL = {
    "solenoid": "central\nsolenoid",
    "divertor": "divertor",
    "other": "other PF",
}


def load(path):
    with path.open() as stream:
        record = json.load(stream)
    if record.get("phase") != "complete":
        raise SystemExit("the receipt is not complete")
    return record


def style():
    plt.style.use(str(STYLE))
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "figure.figsize": (14, 7.2),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path, default=None)
    args = parser.parse_args()

    record = load(args.receipt)
    meshes = record["groups"]["meshes"]
    first = sorted(meshes)[0]
    order = [group for group in ORDER if group in meshes[first]["coefficients"]]
    positions = list(range(len(order)))
    labels = [LABEL.get(group, group) for group in order]

    style()
    figure, axis = plt.subplots(layout="constrained")
    for value, text in ((-1.0, "inverted iron"), (1.0, "iron as built")):
        axis.axvline(value, color=REFERENCE, lw=1.2, ls=":", zorder=1)
        axis.text(
            value,
            1.01,
            text,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=14,
            color=REFERENCE,
        )
    axis.axvline(0.0, color="0.82", lw=1.0, zorder=1)

    for mesh, key, colour, filled, offset, marker, label in (
        ("uniform-0.04", "as_built", SUBJECT, True, -0.15, "o", "40 mm, air as built"),
        ("uniform-0.04", "gain_fitted", SUBJECT, False, 0.15, "o", "40 mm, gain"),
        ("uniform-0.08", "as_built", SECOND, False, 0.0, "D", "80 mm, air as built"),
    ):
        if mesh not in meshes:
            continue
        rows = [meshes[mesh]["coefficients"][group] for group in order]
        axis.errorbar(
            [row[key]["slope"] for row in rows],
            [position + offset for position in positions],
            xerr=[row[key]["slope_error"] for row in rows],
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

    axis.set_yticks(positions, labels)
    axis.set_ylim(-0.6, len(order) - 0.4)
    axis.set_xlabel("fitted coefficient on the coil group's iron field")
    axis.spines[["top", "right"]].set_visible(False)
    handles, names = axis.get_legend_handles_labels()
    figure.legend(
        handles=handles, labels=names, loc="outside upper left", ncols=3, frameon=False
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    if args.raster is not None:
        figure.savefig(args.raster, format="png", dpi=200)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
