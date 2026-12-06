"""Draw the wall-current discriminator figure from the committed receipt.

Two panels.  Left: the fitted common gain against the calibrated probe residual,
with a short arrow from each coil-only arm to the same arm carrying the free wall
current, so the reader sees exactly what the wall current buys; the fitted-current
reference and the gain band are marked.  Right: the wall current each arm wants,
with its least-squares uncertainty, against a zero rule.

It reads only the receipt, so the figure cannot disagree with the table.

Run::

    python -m scripts.west_measurement_validation.plot_wall_discriminator \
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
import numpy as np

from scripts.west_measurement_validation.plot_coil_gap import check, style

MEASURED_COLOR = "#2f6f9f"
FITTED_COLOR = "#2e8b57"
REFERENCE_COLOR = "#929292"
MARKER = {"A": "o", "B": "s"}
SLICE_LABEL = {"A": "57410, 32.000663 s", "B": "57410-fp, 32.098967 s"}
GAIN_BAND = (0.85, 1.15)


def load(receipt):
    """Return a complete receipt, refusing one the figure cannot be drawn from."""
    record = json.loads(record_text(receipt))
    if record.get("phase") != "complete":
        raise ValueError("the receipt is not complete")
    for key in ("slices", "controls"):
        if not isinstance(record.get(key), dict):
            raise ValueError(f"the receipt carries no {key}")
    for name in ("A", "B"):
        if "as_measured" not in record["slices"][name]["variants"]:
            raise ValueError(f"slice {name} carries no wall arm")
        if "as_measured" not in record["controls"][name]["variants"]:
            raise ValueError(f"control {name} carries no wall arm")
    return record


def record_text(receipt):
    """Return the receipt's text, so a JSON error names the right file."""
    return Path(receipt).read_text()


def variant(record, kind, name):
    """Return a slice's or control's reported variant, preferring subtracted B."""
    entry = record["slices"][name] if kind == "measured" else record["controls"][name]
    variants = entry["variants"]
    return variants.get("plasma_subtracted", variants["as_measured"])


def coil_only(record, kind, name):
    entry = record["slices"][name] if kind == "measured" else record["controls"][name]
    return entry["coil_only"]


def arms(record):
    """Return one row per (current set, slice) with coil-only and wall points."""
    rows = []
    for kind, colour in (("measured", MEASURED_COLOR), ("fitted", FITTED_COLOR)):
        for name in ("A", "B"):
            wall = variant(record, kind, name)
            base = coil_only(record, kind, name)
            rows.append(
                dict(
                    kind=kind,
                    slice=name,
                    colour=colour,
                    wall_gain=wall["gain"],
                    wall_gain_error=wall["gain_error"],
                    wall_rms=wall["calibrated_rms_mT"],
                    wall_current=wall["wall_current_A"],
                    wall_current_error=wall["wall_current_error_A"],
                    base_gain=base["gain"],
                    base_rms=base["calibrated_rms_mT"],
                )
            )
    return rows


def draw(record, path):
    style()
    figure, (gain_axis, current_axis) = plt.subplots(
        1, 2, figsize=(14.0, 7.2), layout="constrained"
    )
    rows = arms(record)

    for row in rows:
        gain_axis.annotate(
            "",
            xy=(row["wall_rms"], row["wall_gain"]),
            xytext=(row["base_rms"], row["base_gain"]),
            arrowprops=dict(
                arrowstyle="-|>",
                color=row["colour"],
                linewidth=2.0,
                mutation_scale=14,
            ),
            zorder=3,
        )
        gain_axis.scatter(
            [row["base_rms"], row["wall_rms"]],
            [row["base_gain"], row["wall_gain"]],
            marker=MARKER[row["slice"]],
            s=55,
            facecolor=[row["colour"], row["colour"]],
            edgecolor=["white", row["colour"]],
            linewidths=[1.2, 1.2],
            zorder=4,
        )
        gain_axis.errorbar(
            row["wall_rms"],
            row["wall_gain"],
            yerr=row["wall_gain_error"],
            color=row["colour"],
            linewidth=1.2,
            capsize=3.0,
            zorder=4,
        )

    label_spec = {
        ("measured", "A"): (8, -14),
        ("measured", "B"): (-62, -20),
        ("fitted", "B"): (8, -14),
    }
    for row in rows:
        if (row["kind"], row["slice"]) not in label_spec:
            continue
        dx, dy = label_spec[(row["kind"], row["slice"])]
        gain_axis.annotate(
            f"{row['kind']} {row['slice']}",
            xy=(row["base_rms"], row["base_gain"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=13,
            color=row["colour"],
            ha="left" if dx >= 0 else "right",
            va="center",
            zorder=5,
        )

    reference = record["verdict"]
    ref_rms = reference["imas_efit_calibrated_rms_mT"]
    ref_gain = reference["imas_efit_gain"]
    gain_axis.scatter(
        [ref_rms], [ref_gain], marker="*", s=220, color=REFERENCE_COLOR, zorder=4
    )
    gain_axis.annotate(
        "fitted A (fitted-current reference)",
        xy=(ref_rms, ref_gain),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=13,
        color=FITTED_COLOR,
        zorder=5,
    )
    gain_axis.axvline(ref_rms, color=REFERENCE_COLOR, linewidth=1.2, linestyle=":")
    for level in (GAIN_BAND[0], 1.0, GAIN_BAND[1]):
        gain_axis.axhline(
            level,
            color=REFERENCE_COLOR,
            linewidth=1.2,
            linestyle=":" if level != 1.0 else "-",
            zorder=2,
        )
    gain_axis.set_xlim(0.0, 20.0)
    gain_axis.set_ylim(-0.03, 1.38)
    gain_axis.set_xlabel("calibrated probe RMS [mT]")
    gain_axis.set_ylabel("fitted common gain [1]")

    order = list(reversed(rows))
    positions = np.arange(len(order))
    for position, row in zip(positions, order, strict=True):
        current_axis.errorbar(
            row["wall_current"] / 1e3,
            position,
            xerr=row["wall_current_error"] / 1e3,
            fmt=MARKER[row["slice"]],
            color=row["colour"],
            markersize=7,
            linewidth=1.4,
            capsize=4.0,
            zorder=3,
        )
        current_axis.annotate(
            f"{row['wall_current'] / 1e3:+.0f} +- "
            f"{row['wall_current_error'] / 1e3:.0f} kA",
            xy=(row["wall_current"] / 1e3, position),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            fontsize=12,
            color=row["colour"],
            zorder=4,
        )
    current_axis.axvline(0.0, color="#555555", linewidth=1.2, zorder=2)
    current_axis.set_yticks(
        positions,
        [
            f"{row['kind']} {row['slice']}"
            + (" (plasma subtracted)" if row["slice"] == "B" else "")
            for row in order
        ],
    )
    current_axis.set_xlabel("fitted wall-contour current [kA]")
    current_axis.set_xlim(-205.0, 25.0)
    current_axis.set_ylim(-0.6, len(order) - 0.4)

    handles = [
        Line2D(
            [0],
            [0],
            color=MEASURED_COLOR,
            linewidth=3.0,
            label="measured currents",
        ),
        Line2D([0], [0], color=FITTED_COLOR, linewidth=3.0, label="fitted currents"),
        Line2D(
            [0],
            [0],
            color="#555555",
            marker="o",
            linestyle="none",
            markersize=7,
            label="slice A",
        ),
        Line2D(
            [0],
            [0],
            color="#555555",
            marker="s",
            linestyle="none",
            markersize=7,
            label="slice B",
        ),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
    figure.savefig(path.with_suffix(".svg"))
    check(figure)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    draw(load(args.receipt), args.figure_dir / "wall-discriminator")


if __name__ == "__main__":
    main()
