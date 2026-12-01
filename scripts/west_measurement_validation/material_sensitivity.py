"""Measure the iron arm's sensitivity to the iron permeability table.

A misfit charged to the iron must say how far the fit moves when the iron's
material characteristic moves.  This driver solves the same iron region with the
same persisted interaction operator under the shipped table and under that table
rescaled, and scores every variant against the same probes and flux loops with
the same air-arm calibration the measurement uses.

Three rescales are attempted, because they answer different questions:

``linear``
    only the permeability at or below ``LINEAR_LIMIT_T`` is scaled, which is the
    literal reading of "rescale permeability in the linear region".  It is not
    representable as a single-valued characteristic: at the bound the
    permeability steps while the field does not, so the implied H falls and
    dB/dH is non-positive.  The variant is therefore reported and not solved,
    with the reason recorded, rather than repaired into something else.
``permeability``
    the relative permeability is multiplied at every field.  It is not
    representable: the saturated tail carries values near 1.5, so halving them
    puts the characteristic below 1, which no material has.  Refused below.
``susceptibility``
    the susceptibility (permeability minus one) is scaled at every field, which
    is the physically meaningful form of the same question and keeps every
    value at or above 1.
``field``
    the field axis is scaled, which moves the knee itself while leaving the
    permeability values alone.

Each solved variant is scored against the same probes and flux loops with the
same air-arm calibration the measurement uses, so the reported shift is in the
fit rather than in the characteristic alone.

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

# The permeability peak sits at 1.0 T and the descent through the knee starts
# above 1.2 T, so this bound separates the low-field branch from the saturated
# one.  A rescale confined to the low-field branch is attempted and reported,
# but it is not representable as a single-valued characteristic: at the bound
# the permeability steps up while the field does not, so the implied H falls
# and dB/dH would be non-positive.  The two rescales that stay representable
# are reported instead: one scales the permeability at every field, the other
# scales the field axis and so moves the knee.
LINEAR_LIMIT_T = 1.2

MU0 = 4e-7 * np.pi

VARIANTS = (
    dict(name="nominal", factor=1.0, region="none"),
    dict(name="linear-half", factor=0.5, region="linear"),
    dict(name="linear-one-and-half", factor=1.5, region="linear"),
    dict(name="permeability-half", factor=0.5, region="permeability"),
    dict(name="permeability-one-and-half", factor=1.5, region="permeability"),
    dict(name="susceptibility-half", factor=0.5, region="susceptibility"),
    dict(name="susceptibility-one-and-half", factor=1.5, region="susceptibility"),
    dict(name="field-half", factor=0.5, region="field"),
    dict(name="field-one-and-half", factor=1.5, region="field"),
)


def save(path, record):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return temporary.replace(path)


def scaled_table(b_field, permeability, factor, region):
    """Return ``(b_field, permeability, status)`` for one rescale of the table."""
    field = np.array(b_field, dtype=float)
    table = np.array(permeability, dtype=float)
    if region == "none" or factor == 1.0:
        return field, table, dict(representable=True, note="unchanged")
    if region == "permeability":
        scaled = table * factor
        representable = bool(np.all(scaled >= 1.0))
        return (
            field,
            scaled,
            dict(
                representable=representable,
                note=""
                if representable
                else "relative permeability falls below 1, which no material has",
            ),
        )
    if region == "susceptibility":
        return field, 1.0 + factor * (table - 1.0), dict(representable=True, note="")
    if region == "field":
        return field * factor, table, dict(representable=True, note="")
    if region == "linear":
        scaled = table.copy()
        scaled[field <= LINEAR_LIMIT_T + 1e-9] *= factor
        implied = field / (MU0 * scaled)
        representable = bool(np.all(np.diff(implied) > 0))
        return (
            field,
            scaled,
            dict(
                representable=representable,
                note=""
                if representable
                else "the implied H falls at the bound, so dB/dH is non-positive",
            ),
        )
    raise ValueError(f"unknown region {region!r}")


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
        field_axis, table, status = scaled_table(
            b_field, permeability, variant["factor"], variant["region"]
        )
        if not status["representable"]:
            refused = dict(
                name=variant["name"],
                factor=variant["factor"],
                region=variant["region"],
                representable=False,
                note=status["note"],
                table=[float(value) for value in table],
            )
            record["variants"].append(refused)
            save(args.output / "receipt.json", record)
            print("REFUSED " + json.dumps(refused), flush=True)
            continue
        started = perf_counter()
        solution = iron.solve_magnetisation(
            region,
            external,
            field_axis,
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
            representable=True,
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
    summary = []
    for row in record["variants"]:
        if not row.get("representable", False):
            summary.append(
                dict(
                    name=row["name"],
                    factor=row["factor"],
                    region=row["region"],
                    representable=False,
                    note=row["note"],
                )
            )
            continue
        summary.append(
            dict(
                name=row["name"],
                factor=row["factor"],
                region=row["region"],
                representable=True,
                probe_raw_mT=row["probe"]["raw"]["rms"] * 1e3,
                probe_common_mT=row["probe"]["common"]["rms"] * 1e3,
                probe_own_mT=row["probe"]["own"]["rms"] * 1e3,
                probe_own_gain=row["probe"]["own_calibration"]["gain"],
                loop_raw_Wb=row["loop"]["raw"]["rms"],
                loop_common_Wb=row["loop"]["common"]["rms"],
            )
        )
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
