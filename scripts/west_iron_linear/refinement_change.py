"""Read a graded refinement solve and plot its per-probe change from the coarser mesh.

The refinement verdict is the one-percent test the solve already records, so this
module calls that owner rather than restating its rule, and the figure draws the
measured change against the same limit the receipt carries. A reader can check
the figure from the data rather than from the drawing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from scripts.iron_linear_magnetisation.figure import save_figure  # noqa: E402
from scripts.west_iron_linear.measure import (  # noqa: E402
    REFINEMENT_LIMIT,
    refinement_verdict,
)

MEASURED = "#2e6ea6"
LIMIT = "#929292"
FIGURE = (
    "figures/iron-core-magnetisation/icm-west-8-40-solve/graded-refinement-change.svg"
)


def refinement_row(
    reference_row,
    candidate_row,
    *,
    alternate_row=None,
    alternate_key="cholesky",
    reference_path="",
    candidate_path="",
    alternate_path="",
):
    """The receipt row for one refinement solve, judged by the owner verdict."""
    reference = np.asarray(reference_row["combined"]["magnitude_T"], dtype=float)
    candidate = np.asarray(candidate_row["full_drive"]["magnitude_T"], dtype=float)
    probes = np.asarray(candidate_row["probes_m"], dtype=float)
    assert reference.shape == candidate.shape == (3,)
    assert np.isfinite(reference).all() and np.all(reference > 0)
    assert np.isfinite(candidate).all() and np.all(candidate > 0)
    assert np.array_equal(probes, np.asarray(reference_row["probes_m"], dtype=float)), (
        "the two solves probed different points"
    )
    verdict = refinement_verdict(reference, candidate)
    assert np.all(np.abs(np.asarray(verdict["relative_change"])) < 1.0)
    if "refinement" in candidate_row:
        recorded = np.asarray(candidate_row["refinement"]["relative_change"])
        assert np.allclose(recorded, verdict["relative_change"], rtol=0, atol=1e-15)
    radii = np.hypot(probes[:, 0], probes[:, 1])
    row = {
        "reference_mesh": reference_row["mesh"],
        "candidate_mesh": candidate_row["mesh"],
        "reference_receipt": reference_path,
        "candidate_receipt": candidate_path,
        "reference_revision": reference_row.get("revision"),
        "candidate_revision": candidate_row.get("revision"),
        "reference_unknowns": reference_row.get("unknowns"),
        "candidate_unknowns": candidate_row.get("unknowns"),
        "reference_magnitude_T": reference.tolist(),
        "candidate_magnitude_T": candidate.tolist(),
        "probes_m": probes.tolist(),
        "probe_radius_m": radii.tolist(),
        "relative_change": verdict["relative_change"],
        "maximum_change": verdict["maximum_change"],
        "limit": REFINEMENT_LIMIT,
        "status": verdict["status"],
        "candidate_converged": bool(candidate_row["full_drive"]["converged"]),
        "candidate_iterations": candidate_row["full_drive"].get("iterations"),
        "candidate_device": candidate_row.get("device"),
        "candidate_geometry_digest": candidate_row.get("geometry_digest"),
        "reference_geometry_digest": reference_row.get("geometry_digest"),
        "figure": FIGURE,
    }
    if alternate_row is not None:
        alternate = np.asarray(alternate_row[alternate_key]["magnitude_T"], dtype=float)
        assert alternate.shape == (3,)
        alternate_verdict = refinement_verdict(alternate, candidate)
        assert alternate_verdict["status"] == verdict["status"], (
            "the two graded-16-80 references disagree on the verdict"
        )
        row["alternate_reference_receipt"] = alternate_path
        row["alternate_reference_route"] = alternate_key
        row["alternate_reference_maximum_change"] = alternate_verdict["maximum_change"]
        row["alternate_reference_relative_change"] = alternate_verdict[
            "relative_change"
        ]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--alternate", type=Path)
    parser.add_argument("--alternate-key", default="cholesky")
    args = parser.parse_args()
    reference_row = json.loads(args.reference.read_text())
    candidate_row = json.loads(args.candidate.read_text())
    alternate_row = (
        json.loads(args.alternate.read_text()) if args.alternate is not None else None
    )
    row = refinement_row(
        reference_row,
        candidate_row,
        alternate_row=alternate_row,
        alternate_key=args.alternate_key,
        reference_path=str(args.reference),
        candidate_path=str(args.candidate),
        alternate_path=str(args.alternate) if args.alternate is not None else "",
    )
    args.directory.mkdir(parents=True, exist_ok=True)
    receipt = args.directory / "receipt.json"
    receipt.write_text(json.dumps(row, indent=1) + "\n")

    plt.style.use(
        Path(__file__).parents[1]
        / "magnetisation_high_permeability"
        / "data-ink.mplstyle"
    )
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "graded-refinement-change"}
    )
    fig, axis = plt.subplots(figsize=(14, 7.2), dpi=100)
    radii = np.asarray(row["probe_radius_m"], dtype=float)
    percent = 100 * np.abs(np.asarray(row["relative_change"], dtype=float))
    axis.set_yscale("log")
    axis.plot(
        radii,
        percent,
        linestyle="none",
        marker="o",
        markersize=11,
        markerfacecolor=MEASURED,
        markeredgecolor=MEASURED,
        zorder=5,
    )
    top = 2.0
    floor = min(1e-4, float(percent.min()) / 10)
    axis.axhline(
        100 * REFINEMENT_LIMIT,
        color=LIMIT,
        linestyle=":",
        linewidth=1.2,
        zorder=2,
    )
    axis.set_ylim(floor, top)
    axis.set_xlim(radii.min() - 0.6, radii.max() + 0.9)
    axis.xaxis.set_major_locator(FixedLocator(radii.tolist()))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    for radius, value in zip(radii, percent):
        axis.annotate(
            f"{value:.3g} %",
            (radius, value),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            color=MEASURED,
            zorder=6,
        )
    axis.annotate(
        "1 % limit",
        (radii.max() + 0.75, 100 * REFINEMENT_LIMIT),
        textcoords="offset points",
        xytext=(0, 8),
        ha="right",
        color=LIMIT,
        zorder=6,
    )
    axis.set_xlabel("probe radius [m]")
    axis.set_ylabel("change in |B| [%]")
    axis.margins(y=0)
    fig.subplots_adjust(left=0.115, right=0.98, bottom=0.13, top=0.94)
    checked = save_figure(
        fig,
        args.directory / "graded-refinement-change.svg",
        args.directory / "graded-refinement-change.png",
    )
    print(json.dumps(row, indent=1))
    print(f"checked {len(checked)} text artists")
    plt.close(fig)


if __name__ == "__main__":
    main()
