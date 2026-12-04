"""Re-audit the solved iron field's sign at the WEST probes under the DD projection.

The landed iron-sign audit and the data-dictionary re-score leave one open
question: under the data-dictionary projection the probes fit an iron
coefficient of ``-1.293 +- 0.070``, and a value near minus one is either a sign
error in the iron contribution or the air-core misfit leaking into the fit.
This driver separates the two on one run:

``reproduce``
    rebuild the unprojected air and iron arms from the contraction of the
    archived landed solutions and re-score them under ``measure.project``, the
    data-dictionary form ``B_n = B_R cos(theta) - B_Z sin(theta)``.  The fitted
    global coefficient must match the recorded ``-1.293 +- 0.070``, which is
    the instrument check that this run sees the fields the predecessor saw.
``analytic``
    solve a uniformly magnetised sphere through the same material solver and
    the same projection, and compare the solved bound-current field at known
    probe orientations against the closed-form dipole of its own magnetisation.
    The check is projective: both fields pass through ``measure.project``, so a
    sign fault in the magnetisation direction, the bound-current kernel, the
    (B_R, B_Z) component order or the projection shows as a disagreement with a
    value that does not come from the package.  A sign-flipped field is scored
    through the same check and must fail it, which is the control that the
    check can refuse.
``groups``
    solve the iron with each coil group energised alone (central solenoid,
    divertor, other PF)::

        measured = air + c_g * iron_g + offset

    on the 40 mm and 80 mm meshes.  All ``c_g`` near minus one point to a sign
    error in the iron path; ``c_g`` that disagree in sign or size point to the
    air-core misfit leaking into the fit.

Nothing under ``nova/`` changes and no solver, law, machine description or
curated datum is touched: the per-group iron fields are scratch diagnostics,
and a fitted coefficient is not a correction.

Run one CPU allocation::

    python -m scripts.west_measurement_validation.iron_sign_dd \\
        --output ~/.cache/nova-icm-west-sign-dd/run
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

from nova.biot import magnetisation as iron  # noqa: E402
from scripts.west_measurement_validation import (  # noqa: E402
    inputs,
    measure,
    rescore_projection,
    sign_audit,
)

assert jax.config.jax_enable_x64

ARCHIVE = Path(
    "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
    "r-20261114T144536248146-icm-measurement-validation/evidence"
)
MESH = {"uniform-0.04": "uniform-0.04", "uniform-0.08": "true-80mm"}


def save(path, record):
    """Persist a completed row before the next stage starts."""
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_landed(label):
    """Return the archived landed receipt and its solved material state."""
    directory = ARCHIVE / MESH[label]
    receipt = json.loads((directory / "receipt.json").read_text())
    with (directory / "solution.pkl").open("rb") as stream:
        solution = pickle.load(stream)
    if not solution.converged:
        raise ValueError(f"the archived {label} solution is not converged")
    return receipt, solution


def reproduce(label):
    """Return the DD-projection global fit beside the recorded non-DD one."""
    receipt, solution = load_landed(label)
    built = rescore_projection.vector_arms(receipt, solution)
    dictionary = rescore_projection.projected(built, +1)
    former = rescore_projection.projected(built, -1)
    return dict(
        mesh=label,
        measured=built["angles"].size,
        iron_size=dict(
            dictionary=rescore_projection.iron_size(built, receipt, dictionary),
            former=rescore_projection.iron_size(built, receipt, former),
        ),
        air=dict(
            dictionary=rescore_projection.score(
                built, receipt, dictionary, permutations=20
            ),
            former=rescore_projection.score(built, receipt, former, permutations=20),
        ),
        components=dict(
            air=built["air"].tolist(),
            iron=built["iron"].tolist(),
        ),
        projected=dict(
            air=dictionary["air"].tolist(),
            iron=dictionary["iron"].tolist(),
        ),
    )


def sphere_case(
    mu=1000.0,
    cells=sign_audit.SPHERE_CELL_M,
    tolerance=1e-10,
    iterations=30,
    basis="constant",
):
    """Solve the analytic sphere and score the sign of its field projectively.

    The interior field of a sphere in a uniform applied field is
    ``3 mu_r / (mu_r + 2)`` times the drive along the vertical axis, and its
    exterior field is the dipole of its own magnetisation, so both the
    magnetisation direction (M parallel to the applied field) and the sign of
    the bound-current kernel have closed forms.  The projective arm passes the
    solved bound-current field through ``measure.project`` at three probe
    orientations and compares it with the closed-form dipole passed through the
    same projection.  A sign-flipped field is scored through the same check and
    must fail it.
    """
    result = iron.solve_magnetisation(
        sign_audit.sphere_region(),
        sign_audit.uniform,
        [0.0, 10.0],
        [mu, mu],
        cell_size=cells,
        basis=basis,
        tolerance=tolerance,
        max_iterations=iterations,
    )
    if not result.converged:
        raise SystemExit(f"the sphere control did not converge: {result.termination}")
    centroids = np.asarray(result._mesh.centroids)
    inside = np.linalg.norm(centroids, axis=1) < 0.3
    total = sign_audit.uniform(centroids) + result.field(centroids)
    expected = 3 * mu / (mu + 2) * sign_audit.SPHERE_FIELD_T
    magnetisation = np.asarray(result.iron_magnetisation)[inside]
    moment = (
        4
        * np.pi
        * sign_audit.SPHERE_RADIUS_M**3
        / 3
        * float(np.mean(magnetisation[:, 1]))
    )
    points = np.array([[0.0, 1.0], [1.0, 0.0], [1.5, 0.5]])
    angles = np.array([np.pi / 2, 0.0, 0.4])
    bound = np.asarray(result.field(points))
    exact = sign_audit.dipole_exact(points, moment)
    solved = measure.project(bound, angles)
    reference = measure.project(exact, angles)
    flipped = measure.project(-bound, angles)
    swapped = measure.project(bound[:, ::-1], angles)
    scale = np.max(np.abs(reference))
    return dict(
        mu=mu,
        converged=bool(result.converged),
        cells=int(result.cell_count),
        interior_amplification=float(
            np.mean(total[inside, 1]) / sign_audit.SPHERE_FIELD_T
        ),
        interior_exact_amplification=float(3 * mu / (mu + 2)),
        interior_relative_error=float(np.max(np.abs(total[inside, 1] / expected - 1))),
        magnetisation_parallel_to_drive=bool(np.all(magnetisation[:, 1] > 0)),
        dipole_moment_A_m2=float(moment),
        probe_points=points.tolist(),
        probe_angles=angles.tolist(),
        error_normalisation="max |exact projection| over the probes",
        probe_field_T=bound.tolist(),
        projected_solved_T=solved.tolist(),
        projected_exact_T=reference.tolist(),
        projected_relative_error=float(np.max(np.abs(solved - reference)) / scale),
        sign_flipped_relative_error=float(np.max(np.abs(flipped - reference)) / scale),
        components_swapped_relative_error=float(
            np.max(np.abs(swapped - reference)) / scale
        ),
        drive_reversed_relative_error=float(
            np.max(np.abs(flipped + np.asarray(reference))) / scale
        ),
    )


def group_profile():
    """Return ``[(label, filaments)]`` with one coil group energised at a time."""
    return sign_audit.group_currents(inputs.filaments(), inputs.coil_census())


def group_row(measured, air, field):
    """Fit one group's iron field with the air arm as built and with a free gain."""
    as_built = sign_audit.coefficient(measured, air, field)
    coefficients, error, residual = sign_audit.least_squares(
        np.column_stack((np.ones(len(measured)), air, field)), measured
    )
    return dict(
        as_built=as_built,
        gain_fitted=dict(
            offset=float(coefficients[0]),
            gain=float(coefficients[1]),
            slope=float(coefficients[2]),
            offset_error=float(error[0]),
            gain_error=float(error[1]),
            slope_error=float(error[2]),
            rms_mT=float(np.sqrt(np.mean(residual**2)) * 1e3),
        ),
        sigma_to_zero=float(as_built["slope"] / as_built["slope_error"]),
        sigma_to_minus_one=float((as_built["slope"] + 1.0) / as_built["slope_error"]),
    )


def group_solves(label, profile, diagnostics):
    """Solve the iron for each energised group and project it under the DD form."""
    outline, _ = measure.iron_outline()
    region, b_field, permeability, _ = measure.iron_problem(outline)
    points = measure.probe_points(diagnostics)
    angles = measure.probe_angles(diagnostics)
    rows = {}
    for name, filaments in profile:
        solution, row = measure.solve(
            label,
            region,
            b_field,
            permeability,
            outline.fill,
            outline.cross_field,
            1e-8,
            20,
            filaments=filaments,
        )
        components = solution.bound_currents().field(points)
        rows[name] = dict(
            solve=dict(
                converged=bool(solution.converged),
                termination=solution.termination,
                iterations=int(solution.iterations),
                load_seconds=row["load_seconds"],
                solve_seconds=row["solve_seconds"],
                mu_range=row["mu_range"],
            ),
            components=components.tolist(),
            projected=measure.project(components, angles).tolist(),
        )
        print(f"GROUP {label} {name} " + json.dumps(rows[name]["solve"]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--meshes", nargs="+", default=sorted(MESH))
    parser.add_argument("--skip-analytic", action="store_true")
    parser.add_argument("--skip-groups", action="store_true")
    parser.add_argument("--analytic-only", action="store_true")
    parser.add_argument("--sphere-mu", type=float, default=1000.0)
    parser.add_argument("--sphere-cells", type=float, default=sign_audit.SPHERE_CELL_M)
    parser.add_argument("--sphere-tolerance", type=float, default=1e-10)
    parser.add_argument("--sphere-iterations", type=int, default=30)
    parser.add_argument(
        "--sphere-basis", choices=("constant", "linear"), default="constant"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    record = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        module=str(Path(iron.__file__).resolve()),
        cwd=str(Path.cwd().resolve()),
        command=" ".join([sys.executable, *sys.argv]),
        device=jax.devices()[0].device_kind,
        phase="reproduce",
    )
    save(args.output / "receipt.json", record)

    if args.analytic_only:
        record["analytic"] = dict(
            sphere=sphere_case(
                args.sphere_mu,
                args.sphere_cells,
                args.sphere_tolerance,
                args.sphere_iterations,
                args.sphere_basis,
            )
        )
        record["phase"] = "complete"
        save(args.output / "receipt.json", record)
        print("SPHERE " + json.dumps(record["analytic"]["sphere"]), flush=True)
        return

    diagnostics = inputs.diagnostics()
    measured = np.array(
        [probe["measured"] for probe in diagnostics["probes"] if not probe["toroidal"]]
    )
    record["probes"] = len(measured)
    record["time_s"] = float(diagnostics["time_s"])
    record["reproduce"] = {label: reproduce(label) for label in args.meshes}
    save(args.output / "receipt.json", record)

    if not args.skip_analytic:
        record["analytic"] = dict(
            sphere=sphere_case(
                args.sphere_mu,
                args.sphere_cells,
                args.sphere_tolerance,
                args.sphere_iterations,
                args.sphere_basis,
            )
        )
        save(args.output / "receipt.json", record)

    if not args.skip_groups:
        profile, names = group_profile()
        record["groups"] = dict(members=names, meshes={})
        save(args.output / "receipt.json", record)
        for label in args.meshes:
            rows = group_solves(label, profile, diagnostics)
            air = np.asarray(record["reproduce"][label]["projected"]["air"])
            coefficients = {
                name: group_row(measured, air, np.asarray(row["projected"]))
                for name, row in rows.items()
            }
            record["groups"]["meshes"][label] = dict(
                coefficients=coefficients,
                rows=rows,
            )
            save(args.output / "receipt.json", record)
            print(f"GROUPS {label} " + json.dumps(coefficients), flush=True)

    record["phase"] = "complete"
    save(args.output / "receipt.json", record)
    print(
        "SUMMARY " + json.dumps(record["reproduce"][args.meshes[0]]["iron_size"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
