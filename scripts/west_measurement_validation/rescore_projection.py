"""Re-score the WEST 57410 comparison under the data-dictionary projection.

The landed comparison (``icm-measurement-validation``) stored each arm's probe
field already projected with the harness's old ``B_R cos(theta) + B_Z sin(theta)``
convention.  The probe-gain record established that the data dictionary defines
``B_n = B_R cos(theta) - B_Z sin(theta)``, and a projected scalar cannot be
re-projected from itself, so this script rebuilds the unprojected vector fields
the arms came from and scores them under both conventions:

* the air arm is re-evaluated from the receipt's own coil currents;
* the iron, limb and discrete terms are re-evaluated from the receipt's saved
  ``solution.pkl``, so the landed material solve is reused and nothing is
  re-solved;
* every probe value is formed by ``measure.project``, the one projection, so the
  old arm is ``measure.project(field, -angles)`` (``cos`` is even and ``sin``
  odd, so negating the angle is exactly the old plus sign).

The old arm must reproduce the published receipt to round-off; that match is the
instrument check that the rebuild sees the same fields.  Both arms are then
scored with ``measure.score``, the landed implementation, including the
derangement control.

Run one CPU allocation:
``python -m scripts.west_measurement_validation.rescore_projection --receipt
<dir> --output <dir>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

assert jax.config.jax_enable_x64

from scripts.west_measurement_validation import inputs, measure  # noqa: E402


def load_receipt(directory):
    """Return the landed receipt and its saved material solution."""
    receipt = json.loads((directory / "receipt.json").read_text())
    solution_path = directory / "solution.pkl"
    if not solution_path.is_file():
        raise FileNotFoundError(f"the landed solution {solution_path} is missing")
    with solution_path.open("rb") as stream:
        solution = pickle.load(stream)
    if not solution.converged:
        raise ValueError("the landed material solution is not converged")
    return receipt, solution


def vector_arms(receipt, solution):
    """Return the unprojected probe fields of every arm and the loop terms."""
    diagnostics = inputs.diagnostics()
    angles = measure.probe_angles(diagnostics)
    points = measure.probe_points(diagnostics)
    loops = np.array(
        [[loop["radius"], loop["height"]] for loop in diagnostics["loops"]]
    )
    filaments = inputs.filaments_from(receipt["coil_currents"])
    air = inputs.evaluate(points, filaments)

    outline, machine_row = measure.iron_outline()
    region, b_field, permeability, limb = measure.iron_problem(outline)
    prediction = measure.iron_predictions(
        diagnostics,
        points,
        loops,
        solution,
        limb,
        outline,
        receipt["brick_m"],
        order=24,
    )

    full = solution.bound_currents()
    iron = full.field(points, order=24)
    coefficients = np.asarray(solution.linear_coefficients)
    mask = limb.covered(np.asarray(solution._mesh.centroids))
    limb_coefficients = coefficients.copy()
    limb_coefficients[:, ~mask, :] = 0.0
    limb_currents = full.set_currents(limb_coefficients.reshape(-1))
    limb_vector = limb_currents.field(points, order=24)
    azimuth = np.array(
        [
            probe["toroidal_angle"]
            for probe in diagnostics["probes"]
            if not probe["toroidal"]
        ]
    )
    model = measure.LimbModel(solution, limb, outline.limb_width, receipt["brick_m"])
    discrete = model.cylindrical(points[:, 0], points[:, 1], azimuth)
    return dict(
        angles=angles,
        machine=machine_row["key"],
        outline=dict(
            limb_width_m=float(outline.limb_width),
            limb_depth_m=float(outline.limb_depth),
        ),
        air=air,
        iron=iron,
        limb=limb_vector,
        discrete=discrete,
        iron_loop=prediction["iron_loop"],
        limb_loop=prediction["limb_loop"],
        discrete_loop=prediction["discrete_loop"],
        time_s=float(diagnostics["time_s"]),
    )


def projected(built, sign):
    """Return the four probe arms projected with the ``sign`` vertical term."""
    angles = built["angles"] * sign
    return dict(
        air=measure.project(built["air"], angles),
        iron=measure.project(built["iron"], angles),
        limb=measure.project(built["limb"], angles),
        discrete=measure.project(built["discrete"][:, [0, 2]], angles),
    )


def rebuild_control(built, receipt):
    """Return the largest difference of the old arm from the stored receipt."""
    old = projected(built, -1)
    stored = receipt["iron_only"]
    return dict(
        air=float(
            np.max(np.abs(old["air"] - np.asarray(receipt["air"]["probe_values"])))
        ),
        iron=float(np.max(np.abs(old["iron"] - np.asarray(stored["probe_values"])))),
        limb=float(
            np.max(np.abs(old["limb"] - np.asarray(stored["limb_probe_values"])))
        ),
        discrete=float(
            np.max(
                np.abs(old["discrete"] - np.asarray(stored["discrete_probe_values"]))
            )
        ),
        iron_loop=float(
            np.max(np.abs(built["iron_loop"] - np.asarray(stored["loop_values"])))
        ),
        discrete_loop=float(
            np.max(
                np.abs(
                    built["discrete_loop"] - np.asarray(stored["discrete_loop_values"])
                )
            )
        ),
    )


def score(built, receipt, arms, permutations):
    """Return ``measure.score``'s result for one set of projected probe arms."""
    record = dict(
        measured=receipt["measured"],
        air=dict(
            probe_values=arms["air"].tolist(),
            loop_values=receipt["air"]["loop_values"],
        ),
        iron_only=dict(
            probe_values=arms["iron"].tolist(),
            loop_values=built["iron_loop"].tolist(),
            limb_probe_values=arms["limb"].tolist(),
            limb_loop_values=built["limb_loop"].tolist(),
            discrete_probe_values=arms["discrete"].tolist(),
            discrete_loop_values=built["discrete_loop"].tolist(),
        ),
        limbs={},
    )
    return measure.score(record, permutations)["scores"]


def iron_size(built, receipt, arms):
    """Return the fitted coefficient of the iron term beside the probes.

    ``measured = offset + gain air`` is the landed common calibration, and
    ``measured = offset + gain air + c iron and the probe count`` is the test of
    whether any iron is present.  The uncertainty is ``sigma^2 (X'X)^-1`` on the
    three coefficients.
    """
    target = np.asarray(receipt["measured"]["probe_values"])
    design = np.column_stack((np.ones(target.size), arms["air"], arms["iron"]))
    coefficient, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficient
    degrees = max(target.size - design.shape[1], 1)
    covariance = (float(residual @ residual) / degrees) * np.linalg.pinv(
        design.T @ design
    )
    sigma = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return dict(
        c=float(coefficient[2]),
        c_sigma=float(sigma[2]),
        gain=float(coefficient[1]),
        gain_sigma=float(sigma[1]),
        offset=float(coefficient[0]),
        offset_sigma=float(sigma[0]),
        rms_mT=float(1e3 * np.sqrt(np.mean(residual**2))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=None)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    receipt, solution = load_receipt(args.receipt)
    built = vector_arms(receipt, solution)
    permutations = (
        args.permutations
        if args.permutations is not None
        else int(receipt.get("permutations", 200))
    )
    old = projected(built, -1)
    dictionary = projected(built, +1)
    result = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        command=" ".join([sys.executable, *sys.argv]),
        source_receipt=str(args.receipt.resolve()),
        source_solution=str((args.receipt / "solution.pkl").resolve()),
        mesh=receipt["mesh"],
        operator_excess_over_bound=receipt["iron"].get("operator_excess_over_bound"),
        time_s=built["time_s"],
        machine=built["machine"],
        outline=built["outline"],
        permutations=permutations,
        measured_probe_values=receipt["measured"]["probe_values"],
        rebuild_control_max_abs_T=rebuild_control(built, receipt),
        published_scores=receipt["scores"]["comparison"],
        non_dictionary=score(built, receipt, old, permutations),
        dictionary=score(built, receipt, dictionary, permutations),
        iron_size=dict(
            non_dictionary=iron_size(built, receipt, old),
            dictionary=iron_size(built, receipt, dictionary),
        ),
        probe_arms=dict(
            non_dictionary={key: value.tolist() for key, value in old.items()},
            dictionary={key: value.tolist() for key, value in dictionary.items()},
        ),
    )
    (args.output / "rescore.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("CONTROL " + json.dumps(result["rebuild_control_max_abs_T"]), flush=True)
    print("IRON_SIZE " + json.dumps(result["iron_size"]), flush=True)
    print("DICTIONARY " + json.dumps(result["dictionary"]["comparison"]), flush=True)
    print(
        "NON_DICTIONARY " + json.dumps(result["non_dictionary"]["comparison"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
