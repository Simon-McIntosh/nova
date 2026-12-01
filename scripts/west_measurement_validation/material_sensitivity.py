"""Measure the iron arm's sensitivity to the iron permeability table.

A misfit charged to the iron must say how far the fit moves when the iron's
material characteristic moves.  This driver solves the same iron region with the
same persisted interaction operator under the shipped table and under that table
rescaled, and scores every variant against the same probes and flux loops with
the same air-arm calibration the measurement uses.

Two rescales are run, because they answer different questions:

``linear``
    only the rows at or below ``LINEAR_LIMIT_T`` are scaled, which moves the
    initial and peak permeability while leaving the saturation knee where the
    table puts it.
``whole``
    every row is scaled, which moves the knee instead.

Lowering a row's permeability raises H at that field, so a rescaled table can
cease to be single-valued.  Every table is therefore rebuilt from its implied H
with H made non-decreasing before it is solved, and the number of rows the
monotone repair moved is recorded.

The nominal row is solved here as well, so every variant is compared against a
solve made in the same allocation rather than against a stored score.

One GPU allocation::

    python -m scripts.west_measurement_validation.material_sensitivity \
        --output <dir>

This is a scratch arm.  Nothing here rewrites curated data.
"""

from __future__ import annotations  # noqa: F821

import argparse
import json
from pathlib import Path
from time import perf_counter

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402
import numpy as np  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from scripts.west_measurement_validation import inputs, measure  # noqa: E402

# Rows at or below this field are the table's linear region: the permeability
# peak sits at 1.0 T and the descent through the knee starts above 1.2 T, so a
# rescale bounded here moves the low-field response and leaves the saturated
# branch where the table puts it.
LINEAR_LIMIT_T = 1.2

MU0 = 4e-7 * np.pi

VARIANTS = (
    dict(name="nominal", factor=1.0, region="none"),
    dict(name="linear-half", factor=0.5, region="linear"),
    dict(name="linear-one-and-half", factor=1.5, region="linear"),
    dict(name="whole-half", factor=0.5, region="whole"),
    dict(name="whole-one-and-half", factor=1.5, region="whole"),
)


def save(path, record):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return temporary.replace(path)


def scaled_table(b_field, permeability, factor, region):
    """Return ``(permeability, repair_count)`` under one rescale of the table."""
    if region == "none" or factor == 1.0:
        return np.array(permeability, dtype=float), 0
    scaled = np.array(permeability, dtype=float)
    if region == "linear":
        scaled[b_field <= LINEAR_LIMIT_T + 1e-9] *= factor
    elif region == "whole":
        scaled *= factor
    else:
        raise ValueError(f"unknown region {region!r}")
    # Rebuild from H so the law stays single-valued: H must not decrease with B.
    h_field = b_field / (MU0 * scaled)
    repaired = np.maximum.accumulate(h_field)
    repaired = np.maximum(repaired, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rebuilt = np.where(repaired > 0, b_field / (MU0 * repaired), scaled)
    rebuilt[0] = scaled[0]
    count = int(np.sum(repaired > h_field + 1e-12))
    return rebuilt, count


def score_arm(prediction, target, calibration):
    """Return the raw, common and own scores of one arm."""
    own = measure.affine(prediction, target)
    return dict(
        raw=measure.residual(prediction, target),
        common=measure.residual(measure.mapped(prediction, calibration), target),
        own=measure.residual(measure.mapped(prediction, own), target),
        own_calibration=dict(offset=own[0], gain=own[1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mesh", choices=sorted(measure.MACHINES), default="uniform-0.04"
    )
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument(
        "--air-only",
        action="store_true",
        help="stop after the air arm and the iron outline, before the operator load",
    )
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("the material solve requires float64")
    args.output.mkdir(parents=True, exist_ok=True)

    record = dict(
        device=jax.devices()[0].device_kind,
        mesh=args.mesh,
        linear_limit_T=LINEAR_LIMIT_T,
        tolerance=args.tolerance,
        max_iterations=args.max_iterations,
        phase="reading",
        variants=[],
    )
    save(args.output / "receipt.json", record)

    diagnostics = inputs.diagnostics()
    filaments = inputs.filaments()
    points = measure.probe_points(diagnostics)
    loops = np.array(
        [[loop["radius"], loop["height"]] for loop in diagnostics["loops"]]
    )
    air_probe = measure.project(inputs.evaluate(points, filaments), diagnostics)
    air_loop = inputs.flux(loops, filaments)
    measured_probe = np.array(
        [probe["measured"] for probe in diagnostics["probes"] if not probe["toroidal"]]
    )
    measured_loop = np.array([loop["measured"] for loop in diagnostics["loops"]])
    calibration = dict(
        probe=measure.affine(air_probe, measured_probe),
        loop=measure.affine(air_loop, measured_loop),
    )
    record["air"] = dict(
        probe=score_arm(air_probe, measured_probe, calibration["probe"]),
        loop=score_arm(air_loop, measured_loop, calibration["loop"]),
    )
    record["calibration"] = {
        key: dict(offset=value[0], gain=value[1]) for key, value in calibration.items()
    }
    save(args.output / "receipt.json", record)
    print("AIR " + json.dumps(record["air"]["probe"]), flush=True)
    print("AIRLOOP " + json.dumps(record["air"]["loop"]), flush=True)

    outline, machine_row = measure.iron_outline()
    region, b_field, permeability, _limb = measure.iron_problem(outline)
    record["outline"] = dict(
        machine=str(machine_row["target"]),
        dd_version=machine_row["dd_version"],
        b_field=[float(value) for value in b_field],
        permeability_relative=[float(value) for value in permeability],
        fill_samples=[
            {
                "point": [float(r), float(z)],
                "fill": float(outline.fill(np.array([[r, z]]))[0]),
            }
            for r, z in ((0.5, 2.5), (2.5, 3.0), (5.0, 0.0), (1.0, 0.5), (2.5, 0.5))
        ],
        sections=[
            dict(
                region=item.region, stored=float(item.stored), filled=float(item.filled)
            )
            for item in outline.sections
        ],
    )
    save(args.output / "receipt.json", record)
    if args.air_only:
        print("AIR-ONLY stop", flush=True)
        return

    interaction_path = measure.OPERATOR[args.mesh]
    started = perf_counter()
    interaction = iron.load_magnetisation_interaction(
        interaction_path,
        region=region,
        cell_size=measure.MACHINES[args.mesh]["cell_size"],
        basis="linear",
    )
    record["operator"] = dict(
        path=str(interaction_path),
        bytes=int(interaction_path.stat().st_size),
        load_seconds=perf_counter() - started,
        excess_over_bound=measure.MACHINES[args.mesh]["excess"],
    )
    save(args.output / "receipt.json", record)

    external = inputs.external_field(filaments[:3])
    for variant in VARIANTS:
        if args.only is not None and variant["name"] not in args.only:
            continue
        table, repairs = scaled_table(
            b_field, permeability, variant["factor"], variant["region"]
        )
        started = perf_counter()
        solution = iron.solve_magnetisation(
            region,
            external,
            b_field,
            table,
            cell_size=measure.MACHINES[args.mesh]["cell_size"],
            basis="linear",
            tolerance=args.tolerance,
            max_iterations=args.max_iterations,
            fill_fraction=outline.fill,
            cross_field_factor=outline.cross_field,
            interaction=interaction,
        )
        elapsed = perf_counter() - started
        full = solution.bound_currents()
        iron_probe = measure.project(full.field(points, order=args.order), diagnostics)
        iron_loop = full.psi(loops, order=args.order)
        row = dict(
            name=variant["name"],
            factor=variant["factor"],
            region=variant["region"],
            monotone_repairs=repairs,
            table=[float(value) for value in table],
            solve_seconds=elapsed,
            converged=bool(solution.converged),
            termination=solution.termination,
            iterations=int(solution.iterations),
            mu_range=[
                float(np.min(solution.permeability_relative)),
                float(np.max(solution.permeability_relative)),
            ],
            iron_probe_max_T=float(np.abs(iron_probe).max()),
            iron_probe_rms_T=float(np.sqrt(np.mean(iron_probe**2))),
            iron_loop_max_Wb=float(np.abs(iron_loop).max()),
            probe=score_arm(
                air_probe + iron_probe, measured_probe, calibration["probe"]
            ),
            loop=score_arm(air_loop + iron_loop, measured_loop, calibration["loop"]),
            iron_probe_values=iron_probe.tolist(),
            iron_loop_values=iron_loop.tolist(),
        )
        record["variants"].append(row)
        save(args.output / "receipt.json", record)
        print(
            "VARIANT "
            + json.dumps(
                dict(
                    name=row["name"],
                    converged=row["converged"],
                    iterations=row["iterations"],
                    solve_seconds=row["solve_seconds"],
                    iron_probe_rms_mT=row["iron_probe_rms_T"] * 1e3,
                    probe_raw_mT=row["probe"]["raw"]["rms"] * 1e3,
                    probe_common_mT=row["probe"]["common"]["rms"] * 1e3,
                    probe_own_mT=row["probe"]["own"]["rms"] * 1e3,
                    probe_own_gain=row["probe"]["own_calibration"]["gain"],
                )
            ),
            flush=True,
        )

    record["phase"] = "complete"
    save(args.output / "receipt.json", record)
    print(
        "SUMMARY "
        + json.dumps(
            [
                dict(
                    name=row["name"],
                    probe_raw_mT=row["probe"]["raw"]["rms"] * 1e3,
                    probe_common_mT=row["probe"]["common"]["rms"] * 1e3,
                    probe_own_mT=row["probe"]["own"]["rms"] * 1e3,
                    probe_own_gain=row["probe"]["own_calibration"]["gain"],
                    loop_raw_Wb=row["loop"]["raw"]["rms"],
                    loop_common_Wb=row["loop"]["common"]["rms"],
                )
                for row in record["variants"]
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
