"""Measure the coefficient the WEST 57410 probes ask of the solved iron field.

The landed comparison scores three fixed arms.  Its diagnostic arm,
``air - iron``, fits better than ``air + iron``, which is the signature of a
sign or orientation error somewhere in the iron field path, or of a source
model whose amplitude is wrong by an amount comparable to the iron's own
field.  One fixed arm cannot separate those.  This driver makes the coefficient
free:

    measured = air + c * iron + offset

where ``iron`` is the identity of the solved iron's own field (its bound
currents alone), projected onto each probe's stored orientation, and ``c`` is
fitted with one common offset.  ``c`` near minus one means the iron field the
model adds points against what the measurement needs, so a sign or orientation
error is confirmed independently of any amplitude error in the coil model;
``c`` near plus one rules that out and leaves the iron response's amplitude
and shape as the question.

The same run scores the analytic controls that pin each convention step of the
field path, on geometries whose sign is known without a measurement:

``sphere``
    a uniform external field on a sphere: the interior field is
    ``3 mu_r / (mu_r + 2)`` times the same drive along the same direction,
    above it and parallel to it, so a paramagnetic magnetisation (M parallel
    to the applied field) shows as an amplification greater than one.
``dipole``
    the solved sphere's bound-current field against the closed-form dipole of
    its own magnetisation, so the sign of the kernel that turns M into a field
    at a probe is checked against a value that does not come from the package.
``shell``
    a closed shell in a loop's field shields it by a known factor, so the sign
    of the magnetisation's contribution at an exterior probe is checked on a
    geometry where the iron must oppose the drive, which is the WEST probes'
    geometry (in-vessel probes, iron outboard).

Scratch arms that flip one convention at a time are scored against the
measurement as well, so a step that is wrong names itself by turning the fit
from worse to better.

Run one mesh at a time on a compute partition::

    python -m scripts.west_measurement_validation.sign_audit \\
        --mesh uniform-0.08 --output ~/.cache/nova-icm-west-sign/uniform-0.08
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import subprocess
import sys

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from nova.biot.greens import greens_bz_br  # noqa: E402
from scripts.west_measurement_validation import inputs, measure  # noqa: E402

MU0 = 4e-7 * np.pi

SPHERE_RADIUS_M = 0.5
SPHERE_CELL_M = 0.1
SPHERE_FIELD_T = 0.01
SHELL_CELL_M = 0.04


def save(path, record):
    """Persist a completed row before the next stage starts."""
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def least_squares(design, measured):
    """Return the coefficients, their errors and the residual of a linear model.

    One estimator for every fit in the audit: the two-parameter arm fit and the
    three-parameter group fit differ only in the design matrix they pass.
    """
    design = np.asarray(design, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    coefficients, _, _, _ = np.linalg.lstsq(design, measured, rcond=None)
    residual = measured - design @ coefficients
    degrees = len(measured) - design.shape[1]
    variance = float(residual @ residual) / degrees
    covariance = variance * np.linalg.inv(design.T @ design)
    return coefficients, np.sqrt(np.diag(covariance)), residual


def affine_fit(prediction, measured):
    """Return the offset, slope and their covariance for measured = a + b p."""
    prediction = np.asarray(prediction, dtype=np.float64)
    coefficients, error, _ = least_squares(
        np.column_stack((np.ones(len(prediction)), prediction)), measured
    )
    return dict(
        offset=float(coefficients[0]),
        slope=float(coefficients[1]),
        offset_error=float(error[0]),
        slope_error=float(error[1]),
    )


def score_arm(measured, prediction):
    """Return the RMS, maximum and correlation of one prediction."""
    measured = np.asarray(measured, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    difference = measured - prediction
    spread = float(np.std(prediction))
    correlation = float(np.corrcoef(prediction, measured)[0, 1]) if spread > 0 else 0.0
    return dict(
        rms_mT=float(np.sqrt(np.mean(difference**2)) * 1e3),
        maximum_mT=float(np.abs(difference).max() * 1e3),
        correlation=correlation,
    )


def coefficient(measured, air, field, offset=True):
    """Fit measured = air + offset + c * field and report the residual."""
    measured = np.asarray(measured, dtype=np.float64)
    air = np.asarray(air, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64)
    residual = measured - air
    if offset:
        fit = affine_fit(field, residual)
        prediction = air + fit["offset"] + fit["slope"] * field
    else:
        slope = float(np.dot(field, residual) / np.dot(field, field))
        fit = dict(offset=0.0, slope=slope, offset_error=0.0, slope_error=0.0)
        prediction = air + fit["slope"] * field
    row = score_arm(measured, prediction)
    row.update(fit)
    return row


def shuffle_control(measured, air, field, draws=200):
    """Fit c against deranged iron values, which must carry no signal."""
    measured = np.asarray(measured, dtype=np.float64)
    air = np.asarray(air, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64)
    residual = measured - air
    slopes = []
    rms = []
    for order in measure.derangements(len(field), draws, seed=11):
        shuffled = field[order]
        fit = affine_fit(shuffled, residual)
        prediction = air + fit["offset"] + fit["slope"] * shuffled
        slopes.append(fit["slope"])
        squared = np.linalg.norm(measured - prediction) ** 2 / len(measured)
        rms.append(float(np.sqrt(squared)))
    return dict(
        draws=len(slopes),
        slope_mean=float(np.mean(slopes)),
        slope_std=float(np.std(slopes)),
        slope_minimum=float(np.min(slopes)),
        slope_maximum=float(np.max(slopes)),
        rms_mean_mT=float(np.mean(rms) * 1e3),
        rms_minimum_mT=float(np.min(rms) * 1e3),
    )


def sphere_region(radius=SPHERE_RADIUS_M):
    """Return the axisymmetric half-disk the sphere control has always used."""
    return (
        shapely.Point(0, 0)
        .buffer(radius, 512)
        .intersection(shapely.box(0, -radius, radius, radius))
    )


def uniform(points, strength=SPHERE_FIELD_T):
    return np.tile([0.0, strength], (len(points), 1))


def loop(points):
    bz, br = greens_bz_br(points[:, 0], points[:, 1], 0.05, 0.0)
    return np.column_stack([br, bz])


def dipole_exact(points, moment):
    """Return the field of a z-directed point dipole at ``points``."""
    displacement = np.asarray(points, dtype=np.float64)
    distance = np.linalg.norm(displacement, axis=1)
    unit = displacement / distance[:, None]
    vector = np.array([0.0, float(moment)])
    projection = unit @ vector
    return (
        MU0
        / (4 * np.pi)
        * (3 * projection[:, None] * unit - vector[None, :])
        / distance[:, None] ** 3
    )


def sphere_state(
    probes,
    mu=1000.0,
    cells=SPHERE_CELL_M,
    tolerance=1e-10,
    iterations=30,
    basis="linear",
    drive=1.0,
):
    """Solve the analytic sphere and return its interior check and probe field.

    One solve serves every analytic arm in the audit: the driver's projective
    control and this module's own control differ in the probe set, the basis
    and how the exterior field is scored, not in what is solved.
    """
    probes = np.asarray(probes, dtype=np.float64)

    def applied(points):
        return drive * uniform(points)

    result = iron.solve_magnetisation(
        sphere_region(),
        applied,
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
    total = applied(centroids) + result.field(centroids)
    expected = 3 * mu / (mu + 2) * SPHERE_FIELD_T * drive
    magnetisation = np.asarray(result.iron_magnetisation)[inside]
    moment = 4 * np.pi * SPHERE_RADIUS_M**3 / 3 * float(np.mean(magnetisation[:, 1]))
    return dict(
        mu=float(mu),
        drive=float(drive),
        basis=basis,
        converged=bool(result.converged),
        termination=str(result.termination),
        iterations=int(result.iterations),
        cells=int(result.cell_count),
        interior_amplification=float(np.mean(total[inside, 1]) / SPHERE_FIELD_T),
        interior_exact_amplification=float(3 * mu / (mu + 2) * drive),
        interior_relative_error=float(
            np.max(np.abs(total[inside, 1] / expected - 1)),
        ),
        magnetisation_parallel_to_drive=bool(np.all(magnetisation[:, 1] * drive > 0)),
        magnetisation_mean=float(np.mean(magnetisation[:, 1])),
        dipole_moment_A_m2=float(moment),
        field=np.asarray(result.field(probes)),
        exact=dipole_exact(probes, moment),
    )


SPHERE_PROBES = np.array([[0.0, 1.0], [0.0, -1.0], [1.0, 0.0], [2.0, 0.0], [0.0, 2.0]])


def sphere_control(mu=1000.0):
    """Score the paramagnetic direction and the bound-current kernel sign."""
    state = sphere_state(SPHERE_PROBES, mu=mu)
    field = state["field"]
    exact = state["exact"]
    return dict(
        mu=state["mu"],
        converged=state["converged"],
        cells=state["cells"],
        interior_amplification=state["interior_amplification"],
        interior_exact_amplification=state["interior_exact_amplification"],
        interior_relative_error=state["interior_relative_error"],
        interior_magnetisation_parallel_to_drive=state[
            "magnetisation_parallel_to_drive"
        ],
        interior_magnetisation_mean=state["magnetisation_mean"],
        dipole_ratio=float(np.mean(field[:, 1] / exact[:, 1])),
        dipole_relative_error=float(np.max(np.abs(field / exact - 1))),
    )


def probe_set(diagnostics):
    """Return the poloidal probes' points, orientations and measured values."""
    selected = [probe for probe in diagnostics["probes"] if not probe["toroidal"]]
    return (
        np.array([[probe["radius"], probe["height"]] for probe in selected]),
        np.array([probe["angle"] for probe in selected]),
        np.array([probe["measured"] for probe in selected]),
    )


def solve_or_load(mesh, output, outline, region, b_field, permeability):
    """Return the solved iron, reusing the solution this run persisted."""
    path = output / "solution.pkl"
    if path.is_file():
        with path.open("rb") as stream:
            return pickle.load(stream), dict(reused=True, path=str(path))
    solution, row = measure.solve(
        mesh,
        region,
        b_field,
        permeability,
        outline.fill,
        outline.cross_field,
        1e-8,
        20,
    )
    with path.open("wb") as stream:
        pickle.dump(solution, stream)
    return solution, row


def group_selector(names):
    """Partition the census names into the solenoid, divertor and other-PF groups."""
    divertor = [name for name in names if name.lower().startswith("divertor")]
    # The census carries mixed case, so every exclusion is compared lowercased:
    # a set holding original-case names never matches a lowercased lookup, and
    # the divertor coils then fall into the other-PF group as well, which makes
    # that group the union of two drives rather than the rest of the PF set.
    excluded = {"a", *(name.lower() for name in divertor)}
    return dict(
        solenoid=[name for name in names if name.lower() == "a"],
        divertor=divertor,
        other=[name for name in names if name.lower() not in excluded],
    )


def group_currents(filaments, census):
    """Return ``[(name, filaments)]`` with only one coil group energised."""
    currents = filaments[3]
    names = [str(coil["name"]) for coil in census]
    selector = group_selector(names)
    rows = []
    for label, members in selector.items():
        subset = {name: (currents[name] if name in members else 0.0) for name in names}
        rows.append((label, inputs.filaments_from(subset)))
    return rows, dict(selector)


def group_iron(
    profile,
    mesh,
    region,
    b_field,
    permeability,
    outline,
    points,
    diagnostics,
    with_diagnostics=False,
):
    """Solve the iron for each energised group and project its field."""
    rows = {}
    for label, filaments in profile:
        iron_solution, row = measure.solve(
            mesh,
            region,
            b_field,
            permeability,
            outline.fill,
            outline.cross_field,
            1e-8,
            20,
            filaments=filaments,
        )
        components = iron_solution.bound_currents().field(points)
        projected = measure.project(components, measure.probe_angles(diagnostics))
        if not with_diagnostics:
            rows[label] = projected
            continue
        rows[label] = dict(
            projected=projected.tolist(),
            components=components.tolist(),
            solve=dict(
                converged=bool(iron_solution.converged),
                termination=str(iron_solution.termination),
                iterations=int(iron_solution.iterations),
                load_seconds=row["load_seconds"],
                solve_seconds=row["solve_seconds"],
                mu_range=row["mu_range"],
            ),
        )
    return rows


def shell_region():
    """Return the closed spherical shell the shielding control uses."""
    return (
        shapely.Point(0, 0)
        .buffer(1.0, 512)
        .difference(shapely.Point(0, 0).buffer(0.9, 512))
        .intersection(shapely.box(0, -1.0, 1.0, 1.0))
    )


def shell_control(mu=1000.0, ratio=0.9):
    """Score the shielding sign: the iron must oppose the drive outside."""
    result = iron.solve_magnetisation(
        shell_region(),
        loop,
        [0.0, 10.0],
        [mu, mu],
        cell_size=SHELL_CELL_M,
        tolerance=1e-10,
        max_iterations=30,
    )
    if not result.converged:
        raise SystemExit(f"the shell control did not converge: {result.termination}")
    probes = np.array([[2.0, 0.0], [0.0, 2.0], [3.0, 1.0]])
    drive = loop(probes)
    total = drive + result.field(probes)
    shielding = np.linalg.norm(drive, axis=1) / np.linalg.norm(total, axis=1)
    exact = ((2 * mu + 1) * (mu + 2) - 2 * (mu - 1) ** 2 * ratio**3) / (9 * mu)
    return dict(
        mu=mu,
        cells=int(result.cell_count),
        shielding=shielding.tolist(),
        exact_shielding=float(exact),
        relative_error=float(np.max(np.abs(shielding / exact - 1))),
        iron_opposes_drive=bool(
            np.all(np.linalg.norm(total, axis=1) < np.linalg.norm(drive, axis=1))
        ),
    )


def scratch_arms(measured, air, components, diagnostics):
    """Score the same field under each convention the path could have flipped.

    Two of the conventions coincide on a projected scalar and so carry one arm,
    not two: negating the field vector negates every component, and negating the
    projection negates the scalar it produces, so the two give the same probe
    values and no arm can tell them apart.  The component swap is the arm that
    separates an orientation error from a sign error, because it is the only one
    that changes the pattern rather than flipping it.
    """
    field = measure.project(components, measure.probe_angles(diagnostics))
    swapped = measure.project(components[:, ::-1], measure.probe_angles(diagnostics))
    return dict(
        as_built=coefficient(measured, air, field),
        negated=coefficient(measured, air, -field),
        components_swapped=coefficient(measured, air, swapped),
        add_fixed=score_arm(measured, air + field),
        subtract_fixed=score_arm(measured, air - field),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mesh", choices=sorted(measure.MACHINES), default="uniform-0.08"
    )
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--groups", action="store_true")
    parser.add_argument("--skip-analytic", action="store_true")
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("the material solve requires float64")
    args.output.mkdir(parents=True, exist_ok=True)

    record = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        module=str(Path(iron.__file__).resolve()),
        cwd=str(Path.cwd().resolve()),
        command=" ".join([sys.executable, *sys.argv]),
        device=jax.devices()[0].device_kind,
        mesh=args.mesh,
        permutations=args.permutations,
        phase="reading",
    )
    save(args.output / "receipt.json", record)

    diagnostics = inputs.diagnostics()
    points, _, measured = probe_set(diagnostics)
    filaments = inputs.filaments()
    air_components = inputs.evaluate(points, filaments)
    air = measure.project(air_components, measure.probe_angles(diagnostics))
    raw = score_arm(measured, air)
    common = affine_fit(air, measured)
    record.update(
        probes=len(points),
        source=inputs.source_record(),
        air=dict(
            raw=raw,
            common_calibration=common,
            common=score_arm(measured, common["offset"] + common["slope"] * air),
        ),
    )
    save(args.output / "receipt.json", record)

    if not args.skip_analytic:
        record["analytic"] = dict(
            sphere=sphere_control(),
            shell=shell_control(),
        )
        save(args.output / "receipt.json", record)

    outline, machine_row = measure.iron_outline()
    region, b_field, permeability, limb = measure.iron_problem(outline)
    solution, iron_row = solve_or_load(
        args.mesh, args.output, outline, region, b_field, permeability
    )
    record["iron"] = dict(row=iron_row, machine=str(machine_row["target"]))
    save(args.output / "receipt.json", record)

    components = solution.bound_currents().field(points)
    field = measure.project(components, measure.probe_angles(diagnostics))
    record["vectors"] = dict(
        measured=measured.tolist(),
        air=air.tolist(),
        iron=field.tolist(),
        iron_radial=components[:, 0].tolist(),
        iron_vertical=components[:, 1].tolist(),
    )
    record["coefficient"] = coefficient(measured, air, field)
    record["coefficient_without_offset"] = coefficient(
        measured, air, field, offset=False
    )
    calibrated_air = common["offset"] + common["slope"] * air
    record["coefficient_common_air"] = coefficient(measured, calibrated_air, field)
    record["scratch"] = scratch_arms(measured, air, components, diagnostics)
    record["shuffle"] = shuffle_control(measured, air, field, args.permutations)
    save(args.output / "receipt.json", record)

    if args.groups:
        census = inputs.coil_census()
        profile, names = group_currents(filaments, census)
        rows = group_iron(
            profile,
            args.mesh,
            region,
            b_field,
            permeability,
            outline,
            points,
            diagnostics,
        )
        record["groups"] = dict(
            members=names,
            coefficients={
                label: coefficient(measured, air, values)
                for label, values in rows.items()
            },
            vectors={label: values.tolist() for label, values in rows.items()},
        )
        save(args.output / "receipt.json", record)

    record["phase"] = "complete"
    save(args.output / "receipt.json", record)
    print("SUMMARY " + json.dumps(record["coefficient"]), flush=True)


if __name__ == "__main__":
    main()
