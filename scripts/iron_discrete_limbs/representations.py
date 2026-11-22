"""Compare the affine limb field with its cell-value-only reduction.

The linear-basis magnetisation carries a cell value and two in-plane gradients
per cell. A uniform brick model samples only the cell value. This script reads a
saved solve and reports, on the midplane radial line, the axisymmetric limb
field from the full affine state and from the cell values alone, so that a
difference between the brick average and the affine field can be attributed to
the intra-cell gradients rather than to the discrete six-limb arrangement.

Run: ``python -m scripts.iron_discrete_limbs.representations --output <dir>``.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from scripts.iron_limb_production.outline import outline, save


def cell_values(coefficients):
    """Return the coefficient state with the in-plane gradients removed.

    Each cell carries a value and two in-plane gradients; a uniform brick
    samples the value alone, so the reduction isolates what the gradients
    contributes to the limb field.
    """
    reduced = np.array(coefficients, dtype=float)
    reduced[:, :, 1:] = 0.0
    return reduced


def measure(output):
    """Report the affine and cell-value limb fields on the midplane."""
    with (output / "solution.pkl").open("rb") as stream:
        solution = pickle.load(stream)
    source = outline()
    limb = next(item for item in source.regions if item.kind == "limb")
    summary = json.loads((output / "summary.json").read_text())
    radius = np.asarray(summary["average_radius_m"])
    height = np.zeros_like(radius)

    cell_centroids = np.asarray(solution._mesh.centroids)
    limb_cells = limb.covered(cell_centroids)
    coefficients = np.asarray(solution.linear_coefficients).copy()
    coefficients[:, ~limb_cells, :] = 0.0
    points = np.column_stack((radius, height))

    affine = (
        solution.bound_currents().set_currents(coefficients.reshape(-1)).field(points)
    )
    value_only = cell_values(coefficients)
    reduced = (
        solution.bound_currents().set_currents(value_only.reshape(-1)).field(points)
    )

    difference = np.linalg.norm(affine - reduced, axis=1)
    magnitude = np.maximum(np.linalg.norm(affine, axis=1), 1e-30)
    beyond = radius > limb.bounds[2] + summary["average"]["beyond_offset_m"]
    discrete = np.asarray(
        summary["average"]["height_samples"][f"{summary['heights_m'][0]:.3f}"][
            "discrete_vertical_T"
        ]
    )
    axisymmetric = affine[:, 1]
    return dict(
        revision=summary["revision"],
        radius_m=radius.tolist(),
        affine_radial_T=affine[:, 0].tolist(),
        affine_vertical_T=affine[:, 1].tolist(),
        value_only_radial_T=reduced[:, 0].tolist(),
        value_only_vertical_T=reduced[:, 1].tolist(),
        discrete_vertical_T=discrete.tolist(),
        vertical_ratio_value_only=(discrete[beyond] / reduced[beyond, 1]).tolist(),
        vertical_ratio_affine=(discrete[beyond] / axisymmetric[beyond]).tolist(),
        beyond_mask=beyond.tolist(),
        relative_difference=(difference / magnitude).tolist(),
        beyond_max_relative=float((difference / magnitude)[beyond].max()),
        beyond_median_relative=float(np.median((difference / magnitude)[beyond])),
        beyond_median_value_ratio=float(
            np.median(discrete[beyond] / reduced[beyond, 1])
        ),
        beyond_median_affine_ratio=float(
            np.median(discrete[beyond] / axisymmetric[beyond])
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = measure(args.output)
    save(args.output / "representations.json", record)
    print(
        "REPRESENTATIONS "
        + json.dumps(
            {
                key: record[key]
                for key in (
                    "beyond_max_relative",
                    "beyond_median_value_ratio",
                    "beyond_median_affine_ratio",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
