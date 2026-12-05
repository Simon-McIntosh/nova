"""Draw the coil-sign figure from the committed receipt.

Four panels, one per reported quantity, each comparing the as-built air-core
field with the three one-group current-sign flips at both startup slices:
near-radial correlation, all-probe correlation, the change in calibrated probe
RMS, and the common gain.  The bar's thresholds are drawn where they apply: the
as-built residual a flip must halve, and the gain band 1 +/- 0.15.

It reads only the receipt, so the figure cannot disagree with the table.

Run::

    python -m scripts.west_measurement_validation.plot_coil_sign \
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
from matplotlib.patches import Patch
import numpy as np

from scripts.west_measurement_validation.plot_coil_gap import check, style

ARMS = [
    ("as_built", "as built"),
    ("central_solenoid", "solenoid flip"),
    ("divertor", "divertor flip"),
    ("other_pf", "other PF flip"),
]
SLICE_COLOR = {"A": "#2f6f9f", "B": "#2e8b57"}
SLICE_LABEL = {"A": "57410, 32.000663 s", "B": "57410-fp, 32.098967 s"}


def load(receipt):
    """Return a complete receipt, refusing one the figure cannot be drawn from."""
    record = json.loads(Path(receipt).read_text())
    slices = record.get("slices")
    if not isinstance(slices, dict) or set(slices) != {"A", "B"}:
        raise ValueError("the receipt carries no A and B slices")
    for key, row in slices.items():
        variant = row.get("variants", {}).get("as_measured")
        if not isinstance(variant, dict) or "as_built" not in variant:
            raise ValueError(f"slice {key} carries no as-measured as-built row")
        for arm, _ in ARMS[1:]:
            if arm not in variant["group_flips"]:
                raise ValueError(f"slice {key} carries no {arm} flip")
    return record


def row(record, key, arm):
    """Return one arm's as-measured row at one slice."""
    variant = record["slices"][key]["variants"]["as_measured"]
    return variant["as_built"] if arm == "as_built" else variant["group_flips"][arm]


def draw(record, path):
    style()
    x = np.arange(len(ARMS))
    width = 0.38
    offsets = {"A": -width / 2, "B": width / 2}
    labels = [label for _, label in ARMS]

    figure, axes = plt.subplots(2, 2, figsize=(14.0, 8.4), layout="constrained")
    (near_corr, all_corr), (rms_change, gain) = axes

    for axis, field, title in (
        (
            near_corr,
            "correlation_near_radial",
            "near-radial probes (|sin theta| < 0.4, n = 22)",
        ),
        (all_corr, "correlation", "all 55 probes"),
    ):
        for key in ("A", "B"):
            values = [row(record, key, arm)[field] for arm, _ in ARMS]
            axis.bar(x + offsets[key], values, width, color=SLICE_COLOR[key])
        axis.axhline(0.0, color="#555555", linewidth=1.0, zorder=3)
        axis.set_xticks(x, labels, rotation=20, ha="right", rotation_mode="anchor")
        axis.set_ylim(-1.05, 1.05)
        axis.set_ylabel("correlation [1]")
        axis.set_title(title, fontsize=14)

    for key in ("A", "B"):
        values = [
            row(record, key, arm).get("change_calibrated_rms_mT", 0.0)
            for arm, _ in ARMS
        ]
        rms_change.bar(x + offsets[key], values, width, color=SLICE_COLOR[key])
        reference = row(record, key, "as_built")["calibrated_rms_mT"]
        rms_change.axhline(
            -0.5 * reference, color="#999999", linewidth=1.0, linestyle=":", zorder=3
        )
    rms_change.axhline(0.0, color="#555555", linewidth=1.0, zorder=3)
    rms_change.set_xticks(x, labels, rotation=20, ha="right", rotation_mode="anchor")
    rms_change.set_ylabel("change in calibrated RMS [mT]")
    rms_change.set_title("residual change from as built", fontsize=14)

    for key in ("A", "B"):
        rows = [row(record, key, arm) for arm, _ in ARMS]
        gain.bar(
            x + offsets[key],
            [value["gain"] for value in rows],
            width,
            color=SLICE_COLOR[key],
            yerr=[value["gain_error"] for value in rows],
            error_kw=dict(elinewidth=1.0, capsize=3.0, ecolor="#333333"),
        )
    gain.axhline(1.0, color="#666666", linewidth=1.0, zorder=3)
    for limit in (0.85, 1.15):
        gain.axhline(limit, color="#999999", linewidth=1.0, linestyle=":", zorder=3)
    gain.set_xticks(x, labels, rotation=20, ha="right", rotation_mode="anchor")
    gain.set_ylabel("common gain [1]")
    gain.set_title("calibrated gain, bar is 1 +/- 0.15", fontsize=14)

    handles = [
        Patch(color=SLICE_COLOR[key], label=SLICE_LABEL[key]) for key in ("A", "B")
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#999999",
            linewidth=1.0,
            linestyle=":",
            label="bar threshold",
        )
    )
    figure.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    figure.savefig(path.with_suffix(".svg"))
    figure.savefig(path.with_suffix(".png"), dpi=100)
    check(figure)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    draw(load(args.receipt), args.figure_dir / "coil-sign-flips")


if __name__ == "__main__":
    main()
