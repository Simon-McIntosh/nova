"""Settle the as-built sign and score coil-current sign flips for WEST 57410.

The shared coil-gap spec's candidate 6 asks two questions of the same air-core
model: which sign nova's as-built field carries against the measurement, and
whether flipping a coil group's or a circuit's current sign moves the
calibrated residual or the near-radial correlation.  imas-efit's two earlier
records disagree on the sign of the as-built correlation, so the first question
is settled here by nova's own model.

The arm is a scoring pass over the existing harness rather than a second
harness: probe geometry, filament construction, the projection and the
calibration all come from :mod:`coil_gap`, :mod:`inputs` and :mod:`measure`.
Nothing under ``nova/`` changes; a sign flip is a scratch arm over the as-built
coil set and names no cause.

The calibration is one common offset and gain over all 55 probes, as in the
landed coil-gap record.  The near-radial subset is those probes with
``|sin(theta)| < 0.4`` (the shared spec's definition); its correlation and its
own best gain are reported alongside the all-probe figures.

Slice B's curated copy carries a startup plasma, so slice B is scored twice:
against the measured probes as read, and against the probes with the field of a
single toroidal filament at the plasma centre subtracted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

from scripts.west_measurement_validation import coil_gap, measure, sign_audit  # noqa: E402

DD_VERSION = coil_gap.DD_VERSION
NEAR_RADIAL_SIN = 0.4
PLASMA_RADIUS_M = 2.5
PLASMA_HEIGHT_M = 0.0


def near_radial_mask(angles):
    """Return the mask of probes whose normal is within 0.4 rad of radial."""
    return np.abs(np.sin(np.asarray(angles, np.float64))) < NEAR_RADIAL_SIN


def correlation(prediction, measured):
    """Return the Pearson correlation, or 0 where either side has no spread."""
    prediction = np.asarray(prediction, np.float64)
    measured = np.asarray(measured, np.float64)
    if prediction.size < 2 or np.std(prediction) == 0.0 or np.std(measured) == 0.0:
        return 0.0
    return float(np.corrcoef(prediction, measured)[0, 1])


def subset_fit(prediction, measured, mask):
    """Return a subset's correlation and its own best gain and error."""
    prediction = np.asarray(prediction, np.float64)[mask]
    measured = np.asarray(measured, np.float64)[mask]
    fit = sign_audit.affine_fit(prediction, measured)
    return dict(
        n=int(mask.sum()),
        correlation=correlation(prediction, measured),
        gain=fit["slope"],
        gain_error=fit["slope_error"],
    )


def score(prediction, measured, near_mask):
    """Return the calibrated residual, the all-probe gain and both correlations.

    The common offset and gain are fitted over all probes, as in the landed
    coil-gap record, so the reported calibrated RMS and gain are the bar's
    quantities.  The near-radial subset is scored separately and carries its own
    fit.
    """
    prediction = np.asarray(prediction, np.float64)
    measured = np.asarray(measured, np.float64)
    affine = coil_gap.affine_score(prediction, measured)
    near = subset_fit(prediction, measured, near_mask)
    return dict(
        raw_rms_mT=affine["raw_rms_mT"],
        calibrated_rms_mT=affine["calibrated_rms_mT"],
        gain=affine["gain"],
        gain_error=affine["gain_error"],
        correlation=correlation(prediction, measured),
        correlation_near_radial=near["correlation"],
        near_radial=near,
        probes=int(measured.size),
    )


def flip_group_currents(currents, group):
    """Return ``currents`` with one group's current sign reversed."""
    return {
        name: (value if coil_gap.group_of(name) != group else -value)
        for name, value in currents.items()
    }


def plasma_field(points, angles, current_A):
    """Return the projected field of one filament at the plasma centre."""
    filaments = (
        np.array([PLASMA_RADIUS_M]),
        np.array([PLASMA_HEIGHT_M]),
        np.array([current_A]),
    )
    return coil_gap.project(points, angles, filaments)


def change(row, reference):
    """Return the row's change from the reference in the reported quantities."""
    delta = {
        "change_calibrated_rms_mT": row["calibrated_rms_mT"]
        - reference["calibrated_rms_mT"],
        "change_gain": row["gain"] - reference["gain"],
        "change_correlation": row["correlation"] - reference["correlation"],
        "change_correlation_near_radial": row["correlation_near_radial"]
        - reference["correlation_near_radial"],
    }
    row.update(delta)
    return row


def circuit_summary(path, time, dd_version=DD_VERSION):
    """Return the curated ``pf_active`` circuits and their member coils.

    The shared spec asks for each circuit's sign to be flipped.  A circuit
    carries the coils it connects through ``connections``; a copy with no
    circuits is reported as such rather than scored.
    """
    import imas

    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        index = int(np.argmin(np.abs(times - time)))
        circuits = []
        for circuit in active.circuit:
            members = [
                str(active.coil[int(connection.coil_index)].name)
                for connection in circuit.connections
            ]
            circuits.append(dict(name=str(circuit.name), coils=members))
    finally:
        entry.close()
    return dict(
        count=len(circuits),
        circuits=circuits,
        sample_s=float(times[index]) if times.size else None,
    )


def score_variant(measured, points, angles, currents, near_mask):
    """Return the as-built score and every group flip, on one measurement."""
    as_built = score(
        coil_gap.project(points, angles, coil_gap.build_filaments(currents)),
        measured,
        near_mask,
    )
    flips = {}
    for group in coil_gap.GROUPS:
        flipped = flip_group_currents(currents, group)
        row = score(
            coil_gap.project(points, angles, coil_gap.build_filaments(flipped)),
            measured,
            near_mask,
        )
        flips[group] = change(row, as_built)
    return dict(as_built=as_built, group_flips=flips)


def measure_slice(name, spec):
    """Return the sign record for one slice and each of its measurement variants."""
    path = spec["path"]
    digest = coil_gap.sha256(path / "magnetics.h5")
    if not digest.startswith(spec["magnetics_sha256_prefix"]):
        raise ValueError(
            f"{spec['label']}: magnetics.h5 digest {digest} does not start "
            f"with the pin {spec['magnetics_sha256_prefix']}"
        )
    diagnostic = coil_gap.diagnostics(path, spec["time"])
    currents_record = coil_gap.coil_currents(path, spec["time"])
    currents = {
        key: value["current"] for key, value in currents_record["coils"].items()
    }

    points = measure.probe_points(diagnostic)
    angles = measure.probe_angles(diagnostic)
    names = [probe["name"] for probe in diagnostic["probes"] if not probe["toroidal"]]
    measured = np.array(
        [probe["measured"] for probe in diagnostic["probes"] if not probe["toroidal"]]
    )
    near_mask = near_radial_mask(angles)
    near_names = [nm for nm, keep in zip(names, near_mask, strict=True) if keep]

    variants = {
        "as_measured": score_variant(measured, points, angles, currents, near_mask)
    }
    if abs(float(diagnostic["ip_A"])) > 0.0:
        projected = plasma_field(points, angles, diagnostic["ip_A"])
        variants["plasma_subtracted"] = score_variant(
            measured - projected, points, angles, currents, near_mask
        )
        variants["plasma_subtracted"]["filament"] = dict(
            radius_m=PLASMA_RADIUS_M,
            height_m=PLASMA_HEIGHT_M,
            current_A=float(diagnostic["ip_A"]),
            note="slice plasma current, subtracted from the measured probe values",
        )
        variants["plasma_subtracted"]["removed_field_rms_mT"] = (
            float(np.sqrt(np.mean(projected**2))) * 1e3
        )

    return dict(
        key=name,
        pulse=spec["label"],
        path=str(path),
        time_s=diagnostic["time_s"],
        magnetics_sha256=digest,
        magnetics_samples=diagnostic["magnetics_samples"],
        ip_A=diagnostic["ip_A"],
        pf_active_sample_s=currents_record["sample_s"],
        probes=int(measured.size),
        probes_near_radial=int(near_mask.sum()),
        near_radial_names=near_names,
        near_radial_sin_threshold=NEAR_RADIAL_SIN,
        currents_A=currents,
        groups=coil_gap.GROUPS,
        variants=variants,
        circuits=circuit_summary(path, spec["time"]),
    )


def criteria_all(record):
    """Attach the joint bar to each flip at each slice and across both slices.

    The bar is the landed record's: the calibrated gain within 0.15 of unity and
    the calibrated residual at most half the as-built, at both slices.  The
    as-built reference is recomputed under the same calibration by construction.
    """
    for slice_record in record["slices"].values():
        for variant in slice_record["variants"].values():
            reference = variant["as_built"]

            def flags(row, reference=reference):
                gain_ok = abs(float(row["gain"]) - 1.0) <= 0.15
                rms_ok = float(row["calibrated_rms_mT"]) <= 0.5 * float(
                    reference["calibrated_rms_mT"]
                )
                return dict(
                    gain_within_0_15_of_one=gain_ok,
                    calibrated_at_most_half_as_built=rms_ok,
                    meets_both=gain_ok and rms_ok,
                )

            for group, row in variant["group_flips"].items():
                row["criteria"] = flags(row)

    record["criteria"] = {}
    for group in coil_gap.GROUPS:
        per_variant = {}
        for variant_name in ("as_measured", "plasma_subtracted"):
            per_slice = {}
            for slice_name, slice_record in record["slices"].items():
                variant = slice_record["variants"].get(variant_name)
                per_slice[slice_name] = (
                    None
                    if variant is None
                    else variant["group_flips"][group]["criteria"]
                )
            scored = {key: value for key, value in per_slice.items() if value}
            per_variant[variant_name] = dict(
                slices=per_slice,
                scored_slices=sorted(scored),
                meets_both_at_reported_slices=bool(
                    scored and all(value["meets_both"] for value in scored.values())
                ),
            )
        record["criteria"][group] = per_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, default=None)
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("the measurement requires float64")
    args.output.mkdir(parents=True, exist_ok=True)

    record = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        module=str(Path(__file__).resolve()),
        cwd=str(Path.cwd().resolve()),
        command=" ".join([sys.executable, *sys.argv]),
        device=jax.devices()[0].device_kind,
        groups=coil_gap.GROUPS,
        near_radial_sin_threshold=NEAR_RADIAL_SIN,
        plasma_filament=dict(radius_m=PLASMA_RADIUS_M, height_m=PLASMA_HEIGHT_M),
        phase="reading",
    )
    coil_gap.save(args.output / "receipt.json", record)

    record["slices"] = {}
    for name, spec in coil_gap.SLICES.items():
        record["slices"][name] = measure_slice(name, spec)
        coil_gap.save(args.output / "receipt.json", record)
        print(
            "SLICE " + name + " " + json.dumps(record["slices"][name]["variants"]),
            flush=True,
        )

    criteria_all(record)
    record["phase"] = "complete"
    coil_gap.save(args.output / "receipt.json", record)
    if args.receipt is not None:
        compact = dict(
            revision=record["revision"],
            module=record["module"],
            cwd=record["cwd"],
            command=record["command"],
            device=record["device"],
            groups=record["groups"],
            near_radial_sin_threshold=record["near_radial_sin_threshold"],
            plasma_filament=record["plasma_filament"],
            criteria=record["criteria"],
            slices=record["slices"],
        )
        coil_gap.save(args.receipt, compact)
    print("DONE " + json.dumps({"slices": list(record["slices"])}), flush=True)


if __name__ == "__main__":
    main()
