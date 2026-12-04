"""Compare the WEST 57410 vacuum probes and flux loops against three iron models.

The slice is the pulse's pre-magnetisation sample (32.0 s, zero plasma current,
central solenoid at 29 kA per turn), so every measured poloidal field is the
vacuum response of the coil set plus the iron.  Three model arms are compared:

``air``
    the coils alone, through the pinned external-field quadrature;
``iron``
    the same coils with the iron solved on a persisted uniform
    piecewise-linear operator (the 40 mm operator by default, measured 1.51e-5
    above the demagnetisation bound by ``icm-graded-bound-remeasure``);
``limbs``
    the axisymmetric iron with each return limb's smeared contribution
    replaced by the six-image brick sector at the probes' azimuth.

Each arm is scored by its residual against the measurement.  Two controls
accompany the score: a single offset and gain fitted on the air arm alone (the
DD's production point-coil description has a form error that must not be charged
to an iron arm), and a derangement of the pairing between model position and
measured value, under which a preference that comes from the probes' geometry
has to vanish.

Run one GPU allocation:
``python -m scripts.west_measurement_validation.measure --output <dir>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import subprocess
import sys
from time import perf_counter

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402
import numpy as np  # noqa: E402
import shapely  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from nova.imas.machine import StaticMachineDescription  # noqa: E402
from scripts.west_measurement_validation import inputs  # noqa: E402
from scripts.west_measurement_validation.limbs import LimbModel  # noqa: E402

EVIDENCE = Path("/work/projects/imas_gpu/nova/evidence/iron-core-magnetisation")
MACHINES = {
    "uniform-0.04": dict(cell_size=0.04, excess=1.510e-5),
    "uniform-0.08": dict(cell_size=0.08, excess=1.910e-4),
}
OPERATOR = {
    label: EVIDENCE / "linear-magnetisation" / "west-h200" / f"{label}-operator.npy"
    for label in MACHINES
}
ARMS = ("air", "iron", "limbs")


def save(path, record):
    """Persist a completed row before the next stage starts."""
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def iron_outline():
    """Read the WEST iron outline at the machine manifest's DD pin."""
    manifest = json.loads(inputs.MANIFEST.read_text())
    row = next(
        entry
        for entry in manifest["machine_descriptions"]
        if entry["key"] == "west-dd4-1-0"
    )
    target = inputs.MANIFEST.parent.parent / row["target"]
    outline = StaticMachineDescription.read_west_iron_outline(
        f"imas:hdf5?path={target}", dd_version=row["dd_version"]
    )
    return outline, row


def iron_problem(outline):
    """Return the solved region, its material table and the limb region."""
    machine = outline.description
    table = machine.iron_segments[0].material
    b_field = np.asarray(table.b_field)
    permeability = np.asarray(table.permeability_relative)
    for segment in machine.iron_segments:
        np.testing.assert_array_equal(segment.material.b_field, b_field)
        np.testing.assert_array_equal(
            segment.material.permeability_relative, permeability
        )
    region = shapely.union_all(
        [
            shapely.Polygon(np.column_stack((segment.outline.r, segment.outline.z)))
            for segment in machine.iron_segments
        ]
    )
    if not region.is_valid:
        raise ValueError("the iron region is not a valid polygon")
    limb = next(item for item in outline.regions if item.kind == "limb")
    return region, b_field, permeability, limb


def probe_points(diagnostics):
    return np.array(
        [
            [probe["radius"], probe["height"]]
            for probe in diagnostics["probes"]
            if not probe["toroidal"]
        ]
    )


def probe_angles(diagnostics):
    """Return the poloidal angle of every non-toroidal probe, in radians."""
    return np.array(
        [probe["angle"] for probe in diagnostics["probes"] if not probe["toroidal"]]
    )


def project(field, angles):
    """Return the field component a poloidal probe records along its normal.

    The IMAS data dictionary defines ``magnetics/b_field_pol_probe/field`` as
    the field along

    ``n = cos(poloidal_angle) cos(toroidal_angle) grad(R)
    - sin(poloidal_angle) grad(Z)
    + cos(poloidal_angle) sin(toroidal_angle) grad(Phi)/norm(grad(Phi))``

    Every WEST poloidal probe sits at ``toroidal_angle = 0``, so this reduces to
    ``B_n = B_R cos(theta) - B_Z sin(theta)``.  ``field`` carries ``(B_R, B_Z)``
    in its first two columns.
    """
    cosine = np.cos(angles)
    sine = np.sin(angles)
    return field[:, 0] * cosine - field[:, 1] * sine


def residual(prediction, measured):
    difference = np.asarray(measured) - np.asarray(prediction)
    scale = np.sqrt(np.mean(np.asarray(measured) ** 2))
    return dict(
        rms=float(np.sqrt(np.mean(difference**2))),
        maximum=float(np.abs(difference).max()),
        relative_rms=float(np.sqrt(np.mean(difference**2)) / scale),
        values=difference.tolist(),
    )


def rmse(prediction, measured):
    return float(np.sqrt(np.mean((np.asarray(measured) - prediction) ** 2)))


def solve(
    label,
    region,
    b_field,
    permeability,
    fill,
    cross,
    tolerance,
    max_iterations,
    filaments=None,
):
    """Solve the material problem on the persisted operator of ``label``.

    ``filaments`` is the coil set whose field drives the solve; a caller
    supplies one read at another sample to score that sample's iron arm.
    """
    if filaments is None:
        filaments = inputs.filaments()
    path = OPERATOR[label]
    if not path.is_file():
        raise FileNotFoundError(f"the persisted operator {path} is missing")
    started = perf_counter()
    interaction = iron.load_magnetisation_interaction(
        path,
        region=region,
        cell_size=MACHINES[label]["cell_size"],
        basis="linear",
    )
    loaded = perf_counter() - started
    external = inputs.external_field(filaments[0:3])
    started = perf_counter()
    solution = iron.solve_magnetisation(
        region,
        external,
        b_field,
        permeability,
        cell_size=MACHINES[label]["cell_size"],
        basis="linear",
        tolerance=tolerance,
        max_iterations=max_iterations,
        fill_fraction=fill,
        cross_field_factor=cross,
        interaction=interaction,
    )
    solved = perf_counter() - started
    iron_row = dict(
        operator=str(path),
        operator_bytes=int(path.stat().st_size),
        operator_excess_over_bound=MACHINES[label]["excess"],
        cells=int(solution.cell_count),
        unknowns=int(np.asarray(solution.linear_coefficients).size),
        converged=bool(solution.converged),
        termination=solution.termination,
        iterations=int(solution.iterations),
        residual_history=[float(value) for value in solution.residual_history],
        load_seconds=loaded,
        solve_seconds=solved,
        mu_range=[
            float(np.min(solution.permeability_relative)),
            float(np.max(solution.permeability_relative)),
        ],
    )
    print("IRON " + json.dumps(iron_row), flush=True)
    return solution, iron_row


def iron_predictions(diagnostics, points, loops, solution, limb, outline, brick, order):
    """Return the iron and limb-corrected probe and loop fields of a solution.

    One implementation for the landed sample and for any other sample the
    history measurement scores, so both read the same limb bookkeeping.
    """
    coefficients = np.asarray(solution.linear_coefficients)
    full = solution.bound_currents()
    angles = probe_angles(diagnostics)
    iron_probe = project(full.field(points, order=order), angles)
    iron_loop = full.psi(loops, order=order)
    mask = limb.covered(np.asarray(solution._mesh.centroids))
    if not mask.any():
        raise ValueError("no limb cell on the solved mesh")
    limb_coefficients = coefficients.copy()
    limb_coefficients[:, ~mask, :] = 0.0
    limb_currents = full.set_currents(limb_coefficients.reshape(-1))
    limb_probe = project(limb_currents.field(points, order=order), angles)
    limb_loop = limb_currents.psi(loops, order=order)
    model = LimbModel(solution, limb, outline.limb_width, brick)
    azimuth = np.array(
        [
            probe["toroidal_angle"]
            for probe in diagnostics["probes"]
            if not probe["toroidal"]
        ]
    )
    discrete = model.cylindrical(points[:, 0], points[:, 1], azimuth)
    # ``cylindrical`` returns (B_R, B_phi, B_Z); the probe sees B_R and B_Z.
    discrete_probe = project(discrete[:, [0, 2]], angles)
    discrete_loop = model.averaged_flux(loops[:, 0], loops[:, 1], step=0.15, count=12)
    return dict(
        cells=int(mask.sum()),
        bricks=int(len(model.centres)),
        iron_probe=iron_probe,
        iron_loop=iron_loop,
        limb_probe=limb_probe,
        limb_loop=limb_loop,
        discrete_probe=discrete_probe,
        discrete_loop=discrete_loop,
    )


def derangements(count, draws, seed=7):
    """Yield permutations with no fixed point, for the pairing control."""
    generator = np.random.default_rng(seed)
    identity = np.arange(count)
    produced = 0
    while produced < draws:
        candidate = generator.permutation(count)
        if np.any(candidate == identity):
            continue
        produced += 1
        yield candidate


KEYS = ("probe", "loop")


def assemble(record):
    """Return the model arms and measured vectors a receipt carries.

    One implementation for the measurement and for the offline re-score, so a
    later reader rebuilding the table cannot drift from the run that wrote the
    model values.
    """
    measured = {key: np.asarray(record["measured"][f"{key}_values"]) for key in KEYS}
    air = {key: np.asarray(record["air"][f"{key}_values"]) for key in KEYS}
    arms = {"air": air}
    iron_only = record.get("iron_only")
    if iron_only is None:
        return arms, measured
    offset = {key: np.asarray(iron_only[f"{key}_values"]) for key in KEYS}
    limb = {key: np.asarray(iron_only[f"limb_{key}_values"]) for key in KEYS}
    discrete = {key: np.asarray(iron_only[f"discrete_{key}_values"]) for key in KEYS}
    arms["iron"] = {key: air[key] + offset[key] for key in KEYS}
    arms["limbs"] = {
        key: air[key] + offset[key] - limb[key] + discrete[key] for key in KEYS
    }
    return arms, measured


def affine(prediction, measured):
    """Return the offset and gain of a least-squares affine map onto the data."""
    design = np.column_stack((np.ones(len(measured)), prediction))
    coefficients = np.linalg.lstsq(design, measured, rcond=None)[0]
    return float(coefficients[0]), float(coefficients[1])


def mapped(prediction, pair):
    return pair[0] + pair[1] * np.asarray(prediction)


def score(record, permutations):
    """Score every arm and run the pairing control.

    Three scores per arm. ``raw`` compares the model to the measurement as
    built. ``common`` applies the offset and gain fitted on the air arm alone,
    which removes the production point-coil description's amplitude error
    without letting any iron arm tune its own scale. ``own`` applies that arm's
    own offset and gain, so a difference that survives ``common`` but not
    ``own`` is an amplitude result. ``offset_only`` removes one constant and no
    gain, for the flux loops whose integrator reference fixes an arbitrary
    level.
    """
    arms, measured = assemble(record)
    names = list(arms)
    common = {key: affine(arms["air"][key], measured[key]) for key in KEYS}
    scores = {}
    for arm in names:
        scores[arm] = {}
        for key in KEYS:
            prediction = arms[arm][key]
            target = measured[key]
            own = affine(prediction, target)
            offset = float(np.mean(target - prediction))
            scores[arm][key] = dict(
                raw=residual(prediction, target),
                common=residual(mapped(prediction, common[key]), target),
                common_calibration=dict(offset=common[key][0], gain=common[key][1]),
                own=residual(mapped(prediction, own), target),
                own_calibration=dict(offset=own[0], gain=own[1]),
                offset_only=residual(prediction + offset, target),
                offset=offset,
            )
    if "iron_only" in record:
        iron_only = record["iron_only"]
        record["limbs"]["averaged_vs_smeared"] = {
            key: dict(
                ratio=float(
                    np.sum(np.abs(iron_only[f"discrete_{key}_values"]))
                    / np.sum(np.abs(iron_only[f"limb_{key}_values"]))
                ),
                per_sensor=[
                    float(discrete / smeared) if abs(smeared) > 0 else None
                    for discrete, smeared in zip(
                        iron_only[f"discrete_{key}_values"],
                        iron_only[f"limb_{key}_values"],
                        strict=True,
                    )
                ],
            )
            for key in KEYS
        }
    control = {}
    for key in KEYS:
        predictions = {arm: mapped(arms[arm][key], common[key]) for arm in names}
        pairs = [
            (first, second) for first in names for second in names if first != second
        ]
        observed = {
            f"{first}-{second}": rmse(predictions[first], measured[key])
            - rmse(predictions[second], measured[key])
            for first, second in pairs
        }
        samples = {name: [] for name in observed}
        for order in derangements(len(measured[key]), permutations):
            permuted = measured[key][order]
            for first, second in pairs:
                samples[f"{first}-{second}"].append(
                    rmse(predictions[first], permuted)
                    - rmse(predictions[second], permuted)
                )
        control[key] = dict(
            observed=observed,
            permutation={
                name: dict(
                    mean=float(np.mean(values)),
                    std=float(np.std(values)),
                    minimum=float(np.min(values)),
                    maximum=float(np.max(values)),
                )
                for name, values in samples.items()
            },
        )
    record["calibration"] = {
        key: dict(offset=common[key][0], gain=common[key][1]) for key in KEYS
    }
    record["scores"] = dict(
        comparison={
            key: {
                arm: dict(
                    raw_rms=scores[arm][key]["raw"]["rms"],
                    common_rms=scores[arm][key]["common"]["rms"],
                    own_rms=scores[arm][key]["own"]["rms"],
                    own_gain=scores[arm][key]["own_calibration"]["gain"],
                    offset_rms=scores[arm][key]["offset_only"]["rms"],
                )
                for arm in names
            }
            for key in KEYS
        },
        arms=scores,
        control=control,
    )
    print("SCORES " + json.dumps(record["scores"]["comparison"]), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mesh", choices=sorted(MACHINES), default="uniform-0.04")
    parser.add_argument("--reuse-solution", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--brick", type=float, default=0.10)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--air-only", action="store_true")
    parser.add_argument("--order", type=int, default=24)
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
        tolerance=args.tolerance,
        max_iterations=args.max_iterations,
        brick_m=args.brick,
        permutations=args.permutations,
        phase="reading",
    )
    save(args.output / "receipt.json", record)
    print("PROVENANCE " + json.dumps(record), flush=True)

    diagnostics = inputs.diagnostics()
    record.update(
        source=inputs.source_record(),
        diagnostics=dict(
            probes=len(diagnostics["probes"]),
            poloidal_probes=sum(
                1 for probe in diagnostics["probes"] if not probe["toroidal"]
            ),
            flux_loops=len(diagnostics["loops"]),
            excluded=dict(
                count=sum(1 for probe in diagnostics["probes"] if probe["toroidal"]),
                reason=(
                    "the WEST_BTNG channels are not poloidal field probes at "
                    "this slice: a two-parameter fit of all 55 onto (B_R, B_Z) "
                    "leaves R^2 = 0.008"
                ),
            ),
            time_s=diagnostics["time_s"],
            plasma_current_A=diagnostics["ip_A"],
        ),
    )
    save(args.output / "receipt.json", record)
    print("DIAGNOSTICS " + json.dumps(record["diagnostics"]), flush=True)

    filaments = inputs.filaments()
    record["coil_currents"] = filaments[3]
    points = probe_points(diagnostics)
    loops = np.array(
        [[loop["radius"], loop["height"]] for loop in diagnostics["loops"]]
    )
    air_probe = project(inputs.evaluate(points, filaments), probe_angles(diagnostics))
    air_loop = inputs.flux(loops, filaments)
    measured_probe = np.array(
        [probe["measured"] for probe in diagnostics["probes"] if not probe["toroidal"]]
    )
    measured_loop = np.array([loop["measured"] for loop in diagnostics["loops"]])
    record["air"] = dict(
        probe_values=air_probe.tolist(),
        loop_values=air_loop.tolist(),
        probe_max_T=float(np.abs(air_probe).max()),
        loop_max_Wb=float(np.abs(air_loop).max()),
    )
    record["measured"] = dict(
        probe_values=measured_probe.tolist(), loop_values=measured_loop.tolist()
    )

    if not args.air_only:
        outline, machine_row = iron_outline()
        region, b_field, permeability, limb = iron_problem(outline)
        record["outline"] = dict(
            machine=str(machine_row["target"]),
            dd_version=machine_row["dd_version"],
            limb_width_m=float(outline.limb_width),
            limb_depth_m=float(outline.limb_depth),
            limb_bounds=[float(value) for value in limb.bounds],
        )
        saved = args.output / "solution.pkl"
        if args.reuse_solution and saved.is_file():
            with saved.open("rb") as stream:
                solution = pickle.load(stream)
            previous = args.output / "receipt.json"
            if previous.is_file():
                record["iron"] = json.loads(previous.read_text()).get(
                    "iron", dict(reused=True)
                )
            else:
                record["iron"] = dict(reused=True)
        else:
            solution, iron_row = solve(
                args.mesh,
                region,
                b_field,
                permeability,
                outline.fill,
                outline.cross_field,
                args.tolerance,
                args.max_iterations,
            )
            record["iron"] = iron_row
            with saved.open("wb") as stream:
                pickle.dump(solution, stream)
        save(args.output / "receipt.json", record)

        prediction = iron_predictions(
            diagnostics,
            points,
            loops,
            solution,
            limb,
            outline,
            args.brick,
            args.order,
        )
        iron_probe = prediction["iron_probe"]
        iron_loop = prediction["iron_loop"]
        limb_probe = prediction["limb_probe"]
        limb_loop = prediction["limb_loop"]
        discrete_probe = prediction["discrete_probe"]
        discrete_loop = prediction["discrete_loop"]
        record["limbs"] = dict(
            cells=prediction["cells"],
            bricks=prediction["bricks"],
            discrete_probe_max_T=float(np.abs(discrete_probe).max()),
            axisymmetric_limb_probe_max_T=float(np.abs(limb_probe).max()),
            axisymmetric_limb_loop_max_Wb=float(np.abs(limb_loop).max()),
            discrete_loop_max_Wb=float(np.abs(discrete_loop).max()),
        )
        save(args.output / "receipt.json", record)

        record["iron_only"] = dict(
            probe_values=iron_probe.tolist(),
            loop_values=iron_loop.tolist(),
            limb_probe_values=limb_probe.tolist(),
            limb_loop_values=limb_loop.tolist(),
            discrete_probe_values=discrete_probe.tolist(),
            discrete_loop_values=discrete_loop.tolist(),
        )
        save(args.output / "receipt.json", record)

    score(record, args.permutations)
    record["phase"] = "complete"
    save(args.output / "receipt.json", record)
    print("SUMMARY " + json.dumps(record["scores"]["comparison"]), flush=True)


if __name__ == "__main__":
    main()
