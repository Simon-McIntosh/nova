"""Discriminate a wrong coil current from a missing conductor on WEST 57410.

After the coil-sign and fitted-current records the WEST 57410 startup gap has
two surviving explanations: the curated coil currents (or how they are read) are
wrong, or the coil currents are right and a conductor the model leaves out
supplies the missing field.  A free wall-contour current is the strongest
surviving candidate for the missing conductor.

This driver scores three arms on the same 55 weighted ``WEST_BPOL`` probes, with
the single Data Dictionary projection ``B_n = B_R cos(theta) - B_Z sin(theta)``,
the uniform toroidal current on the curated copy's first-wall contour and no
passive plates:

1. the measured ``pf_active`` currents plus one free wall current, one common
   gain and one common offset, at slices A and B.  Where the probe field can be
   reached with a gain near one and a calibrated residual near the fitted-current
   fit's 5 mT, a missing conductor is the sufficient explanation.  The same arm
   is also fitted with the gain held at one and only the offset free;
2. imas-efit's solver-fitted currents (divertor arm ii, each group at its mean
   fitted value) plus one free wall current, as a control.  A wall current near
   zero means the free coil fit already absorbed the conductor;
3. slice B of both arms with the field of a single toroidal filament carrying
   the slice's plasma current at (2.5, 0) m subtracted, as the coil-sign record
   did, because the curated slice B copy carries a startup plasma.

Every arm is a composition of the existing harness: probe geometry and currents
come from :mod:`coil_gap`, the projection from :mod:`measure`, the filament
quadrature from :mod:`inputs`, and the wall basis and joint fit are
:func:`coil_gap.wall_basis` and :func:`coil_gap.wall_fit`.  Nothing under
``nova/`` changes and no solver, law, machine description or curated datum is
modified or written: both the probe copy and imas-efit's fitted entry are opened
read-only, and a fitted wall current is a diagnostic.

Run one CPU allocation through the shared environment's interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

import imas  # noqa: E402
import jax  # noqa: E402

from scripts.west_measurement_validation import (  # noqa: E402
    coil_gap,
    coil_sign,
    measure,
)

DD_VERSION = coil_gap.DD_VERSION
FITTED_ROOT = Path(
    "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
    "r-20261205T181206275338-w57c-s1/solver"
)
FITTED_DD_VERSION = "4.1.0"
FITTED_TIME_SLICE = 0
MEASURED_MATCH_TOLERANCE_A = 1e-3
PLASMA_RADIUS_M = 2.5
PLASMA_HEIGHT_M = 0.0
PLASMA_CURRENT_MAGNITUDE_A = 3000.0
NEAR_RADIAL_SIN = coil_sign.NEAR_RADIAL_SIN

FITTED = {
    "A": dict(
        path=FITTED_ROOT / "sliceA" / "state",
        sha256_prefix="c5c2eed7a9dbec6f",
    ),
    "B": dict(
        path=FITTED_ROOT / "sliceB" / "state",
        sha256_prefix="308b74611e59552e",
    ),
}

# Each record writes one non-divertor entry per coil; the order is discovered
# by matching because the two fitted records need not agree on it.
ENTRY_COIL_ORDER = ["A", "Bh", "Dh", "Eh", "Fh", "Fb", "Eb", "Db", "Bb"]
DIVERTOR_TOP = [
    "Divertor_top1_HFS",
    "Divertor_top2_HFS",
    "Divertor_top1_LFS",
    "Divertor_top2_LFS",
]
DIVERTOR_BOTTOM = [
    "Divertor_bottom1_HFS",
    "Divertor_bottom2_HFS",
    "Divertor_bottom1_LFS",
    "Divertor_bottom2_LFS",
]
DIVERTOR_ENTRIES = dict(top=[0, 1, 2], bottom=[3, 4, 5])
NON_DIVERTOR_ENTRIES = list(range(6, 15))


def sha256(path):
    """Return the SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_fitted(path, time_slice=FITTED_TIME_SLICE):
    """Return one fitted entry's ``pf_current constraints`` at a time slice."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=FITTED_DD_VERSION)
    try:
        equilibrium = entry.get("equilibrium")
        times = np.asarray(equilibrium.time)
        slice_ = equilibrium.time_slice[time_slice]
        rows = [
            dict(
                measured_A=float(np.asarray(constraint.measured)),
                fitted_A=float(np.asarray(constraint.reconstructed)),
            )
            for constraint in slice_.constraints.pf_current
        ]
        homogeneous = int(equilibrium.ids_properties.homogeneous_time)
    finally:
        entry.close()
    return dict(time_s=float(times[time_slice]), homogeneous=homogeneous, rows=rows)


def interpolated_currents(path, time, dd_version=DD_VERSION):
    """Return each ``pf_active`` coil's current interpolated to ``time``."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    return_dict = {}
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        for coil in active.coil:
            return_dict[str(coil.name)] = float(
                np.interp(time, times, np.asarray(coil.current.data))
            )
    finally:
        entry.close()
    return return_dict


def match_entries(fitted, pf_currents):
    """Map each non-divertor entry to its coil and check the divertor groups.

    Each entry carries one coil's as-read current in ``measured``, so the entry
    is matched to the coil whose ``pf_active`` current it equals.  The match must
    be a bijection over the nine non-divertor coils and within the tolerance;
    otherwise the map is wrong and the node stops rather than scoring a
    mislabelled current.
    """
    rows = fitted["rows"]
    mapping = {}
    used = {}
    for index in NON_DIVERTOR_ENTRIES:
        differences = {
            coil: abs(rows[index]["measured_A"] - pf_currents[coil])
            for coil in ENTRY_COIL_ORDER
        }
        coil = min(differences, key=differences.get)
        if differences[coil] > MEASURED_MATCH_TOLERANCE_A:
            raise ValueError(
                f"entry {index} measured {rows[index]['measured_A']} A matches no "
                f"coil within {MEASURED_MATCH_TOLERANCE_A} A; nearest {coil} at "
                f"{pf_currents[coil]} A"
            )
        if coil in used:
            raise ValueError(f"entries {used[coil]} and {index} both match coil {coil}")
        used[coil] = index
        mapping[coil] = index
    if set(mapping) != set(ENTRY_COIL_ORDER):
        raise ValueError(f"the entries matched only {sorted(mapping)}")
    divertor = {}
    for group, entries in DIVERTOR_ENTRIES.items():
        values = [rows[index]["measured_A"] for index in DIVERTOR_ENTRIES[group]]
        if max(values) - min(values) > MEASURED_MATCH_TOLERANCE_A:
            raise ValueError(f"the {group} divertor entries disagree: {values}")
        coils = DIVERTOR_TOP if group == "top" else DIVERTOR_BOTTOM
        expected = pf_currents[coils[0]]
        if abs(values[0] - expected) > MEASURED_MATCH_TOLERANCE_A:
            raise ValueError(
                f"the {group} divertor entries carry {values[0]} A but the coils "
                f"carry {expected} A"
            )
        divertor[group] = entries
    return dict(coils=mapping, divertor=divertor)


def divertor_groups(fitted):
    """Return each divertor group's fitted values and their spread."""
    rows = fitted["rows"]
    groups = {}
    for group, entries in DIVERTOR_ENTRIES.items():
        fitted_values = [rows[index]["fitted_A"] for index in entries]
        groups[group] = dict(
            entries=entries,
            coils=DIVERTOR_TOP if group == "top" else DIVERTOR_BOTTOM,
            fitted_values_A=fitted_values,
            fitted_mean_A=float(np.mean(fitted_values)),
            fitted_spread_A=float(max(fitted_values) - min(fitted_values)),
        )
    return groups


def group_mean_currents(fitted, mapping, groups):
    """Return the fitted currents with each divertor group at its mean value.

    This is the fitted-currents record's divertor arm ii: every non-divertor
    coil at its own fitted current and every divertor coil at its group's mean
    fitted value.
    """
    rows = fitted["rows"]
    currents = {
        coil: rows[index]["fitted_A"] for coil, index in mapping["coils"].items()
    }
    for group in groups.values():
        for coil in group["coils"]:
            currents[coil] = group["fitted_mean_A"]
    return currents


def gain_one_fit(measured, prediction, basis):
    """Fit ``measured = offset + prediction + current * basis``.

    The common gain is held at one, so only the offset and the wall current are
    free.  The returned RMS is the residual after that offset.
    """
    design = np.column_stack((np.ones(measured.size), basis))
    target = np.asarray(measured, np.float64) - prediction
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficients
    degrees = measured.size - 2
    variance = float(residual @ residual / degrees)
    covariance = variance * np.linalg.inv(design.T @ design)
    return dict(
        offset_T=float(coefficients[0]),
        wall_current_A=float(coefficients[1]),
        wall_current_error_A=float(np.sqrt(covariance[1, 1])),
        rms_mT=float(np.sqrt(np.mean(residual**2))) * 1e3,
    )


def wall_arm(points, angles, measured, currents, basis, census=None):
    """Score one current set with a free wall current, gain and offset.

    ``basis`` is the projected field per ampere of uniform wall-contour current.
    The wall current is an absolute ampere value, as in the landed coil-gap
    record, and is not scaled by the common gain.  Reported: the joint fit's
    gain and offset with their least-squares errors, the fitted wall current,
    the raw residual before the common calibration, the calibrated residual, and
    the correlation of the model (coils plus fitted wall current) with the
    measurement over all probes and over the near-radial subset.  The
    gain-held-at-one arm is fitted separately.
    """
    measured = np.asarray(measured, np.float64)
    prediction = coil_gap.project(
        points, angles, coil_gap.build_filaments(currents, census=census)
    )
    near_mask = coil_sign.near_radial_mask(angles)
    fit = coil_gap.wall_fit(measured, prediction, basis)
    model = prediction + fit["current_A"] * basis
    raw_rms = float(np.sqrt(np.mean((measured - model) ** 2))) * 1e3
    near = coil_sign.subset_fit(model, measured, near_mask)
    fixed = gain_one_fit(measured, prediction, basis)
    return dict(
        gain=fit["gain"],
        gain_error=fit["gain_error"],
        offset_T=fit["offset_T"],
        wall_current_A=fit["current_A"],
        wall_current_error_A=fit["current_error_A"],
        raw_rms_mT=raw_rms,
        calibrated_rms_mT=fit["residual_rms_mT"],
        correlation=coil_sign.correlation(model, measured),
        correlation_near_radial=near["correlation"],
        near_radial=near,
        probes=int(measured.size),
        gain_one=fixed,
    )


def plasma_field(points, angles, current_A):
    """Return the projected field of one toroidal filament at the plasma centre."""
    filaments = (
        np.array([PLASMA_RADIUS_M]),
        np.array([PLASMA_HEIGHT_M]),
        np.array([current_A]),
    )
    return coil_gap.project(points, angles, filaments)


def probe_measurement(diagnostic):
    """Return the points, angles and measured vector of the poloidal probes."""
    points = measure.probe_points(diagnostic)
    angles = measure.probe_angles(diagnostic)
    measured = np.array(
        [probe["measured"] for probe in diagnostic["probes"] if not probe["toroidal"]]
    )
    return points, angles, measured


def measured_currents(path, time):
    """Return ``{coil: current [A]}`` from the slice's ``pf_active``."""
    record = coil_gap.coil_currents(path, time)
    return {key: value["current"] for key, value in record["coils"].items()}


def slice_arms(name, spec):
    """Return arm 1 for one slice, measured and plasma-subtracted where present."""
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
    contour = coil_gap.wall_contour(path)
    points, angles, measured = probe_measurement(diagnostic)
    basis = coil_gap.wall_basis(points, angles, contour)
    as_built = coil_gap.affine_score(
        coil_gap.project(points, angles, coil_gap.build_filaments(currents)), measured
    )

    variants = {"as_measured": wall_arm(points, angles, measured, currents, basis)}
    if abs(float(diagnostic["ip_A"])) > 0.0:
        projected = plasma_field(points, angles, diagnostic["ip_A"])
        variants["plasma_subtracted"] = wall_arm(
            points, angles, measured - projected, currents, basis
        )
        variants["plasma_subtracted"]["filament"] = dict(
            radius_m=PLASMA_RADIUS_M,
            height_m=PLASMA_HEIGHT_M,
            current_A=float(diagnostic["ip_A"]),
            magnitude_A=PLASMA_CURRENT_MAGNITUDE_A,
            note="the slice plasma current, subtracted from the measured probes",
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
        probes_near_radial=int(coil_sign.near_radial_mask(angles).sum()),
        wall_contour_points=int(contour.shape[0]),
        wall_contour_length_m=float(
            np.sqrt((np.diff(contour, axis=0) ** 2).sum(axis=1)).sum()
        ),
        measured_currents_A=currents,
        coil_only=as_built,
        variants=variants,
    )


def control_arm(name, spec):
    """Return the fitted-currents control for one slice, with its mapping.

    Each fitted entry is hash-pinned before it is read, and every entry is
    matched to a coil by its as-read current; the map is recorded.
    """
    fitted_spec = FITTED[name]
    digest = sha256(fitted_spec["path"] / "equilibrium.h5")
    if not digest.startswith(fitted_spec["sha256_prefix"]):
        raise ValueError(
            f"slice {name}: equilibrium.h5 digest {digest} does not start with "
            f"the pin {fitted_spec['sha256_prefix']}"
        )
    path = spec["path"]
    fitted_path_digest = coil_gap.sha256(path / "magnetics.h5")
    if not fitted_path_digest.startswith(spec["magnetics_sha256_prefix"]):
        raise ValueError(
            f"{spec['label']}: magnetics.h5 digest {fitted_path_digest} does not "
            f"start with the pin {spec['magnetics_sha256_prefix']}"
        )
    fitted = read_fitted(fitted_spec["path"])
    pf_currents = interpolated_currents(path, spec["time"])
    mapping = match_entries(fitted, pf_currents)
    groups = divertor_groups(fitted)
    currents = group_mean_currents(fitted, mapping, groups)

    diagnostic = coil_gap.diagnostics(path, spec["time"])
    contour = coil_gap.wall_contour(path)
    points, angles, measured = probe_measurement(diagnostic)
    basis = coil_gap.wall_basis(points, angles, contour)
    coil_only = coil_gap.affine_score(
        coil_gap.project(points, angles, coil_gap.build_filaments(currents)), measured
    )

    variants = {"as_measured": wall_arm(points, angles, measured, currents, basis)}
    if abs(float(diagnostic["ip_A"])) > 0.0:
        projected = plasma_field(points, angles, diagnostic["ip_A"])
        variants["plasma_subtracted"] = wall_arm(
            points, angles, measured - projected, currents, basis
        )
        variants["plasma_subtracted"]["filament"] = dict(
            radius_m=PLASMA_RADIUS_M,
            height_m=PLASMA_HEIGHT_M,
            current_A=float(diagnostic["ip_A"]),
            magnitude_A=PLASMA_CURRENT_MAGNITUDE_A,
            note="the slice plasma current, subtracted from the measured probes",
        )
        variants["plasma_subtracted"]["removed_field_rms_mT"] = (
            float(np.sqrt(np.mean(projected**2))) * 1e3
        )

    return dict(
        key=name,
        pulse=spec["label"],
        fitted_entry=str(fitted_spec["path"]),
        fitted_equilibrium_sha256=digest,
        fitted_equilibrium_sha256_prefix=fitted_spec["sha256_prefix"],
        fitted_time_s=fitted["time_s"],
        fitted_homogeneous_time=fitted["homogeneous"],
        entry_coils=mapping["coils"],
        divertor_entries=mapping["divertor"],
        divertor=groups,
        fitted_currents_A=currents,
        measured_currents_A=pf_currents,
        probes=int(measured.size),
        coil_only=coil_only,
        variants=variants,
    )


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
        dd_version=DD_VERSION,
        fitted_dd_version=FITTED_DD_VERSION,
        fitted_time_slice=FITTED_TIME_SLICE,
        near_radial_sin_threshold=NEAR_RADIAL_SIN,
        plasma_filament=dict(radius_m=PLASMA_RADIUS_M, height_m=PLASMA_HEIGHT_M),
        phase="reading",
    )
    coil_gap.save(args.output / "receipt.json", record)

    record["slices"] = {}
    for name, spec in coil_gap.SLICES.items():
        record["slices"][name] = slice_arms(name, spec)
        coil_gap.save(args.output / "receipt.json", record)
        print(
            "ARM1 " + name + " " + json.dumps(record["slices"][name]["variants"]),
            flush=True,
        )

    record["controls"] = {}
    for name, spec in coil_gap.SLICES.items():
        record["controls"][name] = control_arm(name, spec)
        coil_gap.save(args.output / "receipt.json", record)
        print(
            "CONTROL " + name + " " + json.dumps(record["controls"][name]["variants"]),
            flush=True,
        )

    record["phase"] = "complete"
    record["verdict"] = verdict(record)
    coil_gap.save(args.output / "receipt.json", record)
    if args.receipt is not None:
        coil_gap.save(args.receipt, record)
    print("VERDICT " + json.dumps(record["verdict"]), flush=True)
    print("DONE " + json.dumps({"phase": record["phase"]}), flush=True)


def verdict(record):
    """Return the descriptive flags the discriminator reads, naming no cause."""
    rows = {}
    for name, slice_record in record["slices"].items():
        for variant, row in slice_record["variants"].items():
            rows[f"measured_wall_{name}_{variant}"] = dict(
                wall_current_A=row["wall_current_A"],
                wall_current_error_A=row["wall_current_error_A"],
                gain=row["gain"],
                gain_error=row["gain_error"],
                raw_rms_mT=row["raw_rms_mT"],
                calibrated_rms_mT=row["calibrated_rms_mT"],
                correlation=row["correlation"],
                correlation_near_radial=row["correlation_near_radial"],
                gain_one_rms_mT=row["gain_one"]["rms_mT"],
            )
    for name, control in record["controls"].items():
        for variant, row in control["variants"].items():
            rows[f"fitted_wall_{name}_{variant}"] = dict(
                wall_current_A=row["wall_current_A"],
                wall_current_error_A=row["wall_current_error_A"],
                gain=row["gain"],
                gain_error=row["gain_error"],
                raw_rms_mT=row["raw_rms_mT"],
                calibrated_rms_mT=row["calibrated_rms_mT"],
                correlation=row["correlation"],
                correlation_near_radial=row["correlation_near_radial"],
                gain_one_rms_mT=row["gain_one"]["rms_mT"],
            )
    return dict(
        rows=rows,
        imas_efit_calibrated_rms_mT=5.0582,
        imas_efit_gain=0.8968,
        note=(
            "descriptive rows only; whether the numbers favour a wrong current "
            "or a missing conductor is stated in the receipt's evidence fragment"
        ),
    )


if __name__ == "__main__":
    main()
