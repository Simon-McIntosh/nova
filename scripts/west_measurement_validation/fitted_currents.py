"""Score imas-efit's solver-fitted coil currents through nova's air-core model.

At the WEST 57410 pre-plasma slice nova's air-core field, driven by the
measured ``pf_active`` currents, needs a common gain near 0.2.  imas-efit's
equilibrium solver instead fits the coil currents themselves, and its own coil
model reproduces the measured probes at gain 0.872.  This driver scores the same
fitted currents through nova's independent air-core model, so a gain near unity
would point at the curated currents or at how they are read rather than at
either coil model.

The fitted currents live in a standalone equilibrium entry written by the
solver, one ``pf_current`` constraint per entry.  Entries 6 to 14 carry one coil
each (A, Bh, Dh, Eh, Fh, Fb, Eb, Db, Bb); entries 0 to 2 carry the top-divertor
measured current and entries 3 to 5 the bottom-divertor one, so each group's
four coils cannot be told apart.  Two divertor arms are scored: every divertor
coil at its measured current, and every coil of a group at that group's mean
fitted value.  The spread of the fitted values inside a group is the uncertainty
of the second arm.

Every arm is scored against the same 55 weighted ``WEST_BPOL`` probes with the
lane's one projection ``B_n = B_R cos(theta) - B_Z sin(theta)``, through
:mod:`coil_gap`, :mod:`measure` and :mod:`coil_sign`.  Nothing under ``nova/``
changes and no solver, law, machine description or curated datum is modified or
written: the fitted entry and the probe copy are opened read-only, and no
passive plate current is included because none is fitted and the pre-plasma
plate currents are not part of this state.

Run one CPU allocation.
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

FITTED_ENTRY = Path(
    "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
    "r-20261205T181206275338-w57c-s1/solver/sliceA/state"
)
FITTED_SHA256_PREFIX = "c5c2eed7a9dbec6f"
FITTED_DD_VERSION = "4.1.0"
FITTED_TIME_SLICE = 0
MEASURED_MATCH_TOLERANCE_A = 1e-3
SLICE = coil_gap.SLICES["A"]
LANDED_RECEIPT = Path(__file__).resolve().with_name("west_coil_gap_receipt.json")
IMAS_EFIT_CALIBRATED_RMS_MT = 6.31
IMAS_EFIT_GAIN = 0.872
REPRODUCTION_TOLERANCE = dict(raw_rms_mT=0.02, calibrated_rms_mT=0.02, gain=0.002)

ENTRY_COILS = {
    6: "A",
    7: "Bh",
    8: "Dh",
    9: "Eh",
    10: "Fh",
    11: "Fb",
    12: "Eb",
    13: "Db",
    14: "Bb",
}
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


def sha256(path):
    """Return the SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_fitted(path, dd_version=FITTED_DD_VERSION):
    """Return the fitted entry's ``pf_current`` constraints at one time slice."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        equilibrium = entry.get("equilibrium")
        times = np.asarray(equilibrium.time)
        slice_ = equilibrium.time_slice[FITTED_TIME_SLICE]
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
    return dict(
        time_s=float(times[FITTED_TIME_SLICE]), homogeneous=homogeneous, rows=rows
    )


def interpolated_currents(path, time, dd_version=coil_gap.DD_VERSION):
    """Return each ``pf_active`` coil's current interpolated to ``time``."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        rows = {
            str(coil.name): float(np.interp(time, times, np.asarray(coil.current.data)))
            for coil in active.coil
        }
    finally:
        entry.close()
    return rows


def check_entry_map(fitted, pf_currents):
    """Refuse a fitted entry whose measured values do not match the coils.

    Each entry 6 to 14 carries one coil's as-read current, so its ``measured``
    value must equal that coil's ``pf_active`` current interpolated to the
    slice; entries 0 to 2 and 3 to 5 must carry the top and bottom divertor
    currents.  A mismatch means the entry-to-coil map is wrong and the node
    stops rather than scoring a mislabelled current.
    """
    rows = fitted["rows"]
    mapping = {}
    for index, coil in ENTRY_COILS.items():
        difference = rows[index]["measured_A"] - pf_currents[coil]
        if abs(difference) > MEASURED_MATCH_TOLERANCE_A:
            raise ValueError(
                f"entry {index} measured {rows[index]['measured_A']} A but coil "
                f"{coil} carries {pf_currents[coil]} A (difference {difference} A)"
            )
        mapping[coil] = index
    divertor = {}
    for group, entries in DIVERTOR_ENTRIES.items():
        values = [rows[index]["measured_A"] for index in entries]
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
    """Return each divertor group's measured value, fitted values and spread."""
    rows = fitted["rows"]
    groups = {}
    for group, entries in DIVERTOR_ENTRIES.items():
        measured = [rows[index]["measured_A"] for index in entries]
        fitted_values = [rows[index]["fitted_A"] for index in entries]
        groups[group] = dict(
            entries=entries,
            coils=DIVERTOR_TOP if group == "top" else DIVERTOR_BOTTOM,
            measured_A=float(np.mean(measured)),
            fitted_values_A=fitted_values,
            fitted_mean_A=float(np.mean(fitted_values)),
            fitted_spread_A=float(max(fitted_values) - min(fitted_values)),
        )
    return groups


def as_read_currents(fitted, groups):
    """Return the currents as read from the fitted entry, one per census coil."""
    rows = fitted["rows"]
    currents = {
        coil: rows[index]["measured_A"] for index, coil in ENTRY_COILS.items()
    }
    currents.update({coil: groups["top"]["measured_A"] for coil in DIVERTOR_TOP})
    currents.update({coil: groups["bottom"]["measured_A"] for coil in DIVERTOR_BOTTOM})
    return currents


def fitted_currents(fitted, groups, divertor_arm):
    """Return the fitted currents, with the divertor group set per arm.

    ``divertor_arm`` is ``"measured"`` (arm i: every divertor coil at its
    measured current) or ``"group_mean"`` (arm ii: each divertor group at that
    group's mean fitted value).
    """
    rows = fitted["rows"]
    currents = {
        coil: rows[index]["fitted_A"] for index, coil in ENTRY_COILS.items()
    }
    key = "measured_A" if divertor_arm == "measured" else "fitted_mean_A"
    currents.update({coil: groups["top"][key] for coil in DIVERTOR_TOP})
    currents.update({coil: groups["bottom"][key] for coil in DIVERTOR_BOTTOM})
    return currents


def score_slice(diagnostics, currents):
    """Return the probe score of one current set through nova's air-core model."""
    points = measure.probe_points(diagnostics)
    angles = measure.probe_angles(diagnostics)
    measured = np.array(
        [probe["measured"] for probe in diagnostics["probes"] if not probe["toroidal"]]
    )
    near_mask = coil_sign.near_radial_mask(angles)
    prediction = coil_gap.project(points, angles, coil_gap.build_filaments(currents))
    row = coil_sign.score(prediction, measured, near_mask)
    row["prediction_T"] = prediction.tolist()
    row["measured_T"] = measured.tolist()
    return row


def ratio_by_coil(fitted, groups):
    """Return the fitted-to-measured current ratio for every census coil."""
    rows = fitted["rows"]
    ratios = {
        coil: dict(
            measured_A=rows[index]["measured_A"],
            fitted_A=rows[index]["fitted_A"],
            ratio=rows[index]["fitted_A"] / rows[index]["measured_A"],
            source="entry",
        )
        for index, coil in ENTRY_COILS.items()
    }
    for name, group in groups.items():
        ratio = group["fitted_mean_A"] / group["measured_A"]
        for coil in group["coils"]:
            ratios[coil] = dict(
                measured_A=group["measured_A"],
                fitted_A=group["fitted_mean_A"],
                ratio=ratio,
                fitted_spread_A=group["fitted_spread_A"],
                divertor_group=name,
                source="group_mean",
            )
    return ratios


def landed_reference():
    """Return the landed coil-gap as-built row the as-read arm reproduces."""
    record = json.loads(LANDED_RECEIPT.read_text())
    row = record["slices"]["A"]["candidates"]["as_built"]
    return dict(
        receipt=str(LANDED_RECEIPT),
        revision=record.get("revision"),
        raw_rms_mT=row["raw_rms_mT"],
        calibrated_rms_mT=row["calibrated_rms_mT"],
        gain=row["gain"],
        gain_error=row["gain_error"],
    )


def reproduction_check(row, reference):
    """Return the as-read arm's differences from the landed as-built row."""
    differences = {
        quantity: row[quantity] - reference[quantity]
        for quantity in ("raw_rms_mT", "calibrated_rms_mT", "gain")
    }
    return dict(
        reference=reference,
        differences=differences,
        tolerances=REPRODUCTION_TOLERANCE,
        within_tolerance=all(
            abs(differences[quantity]) <= tolerance
            for quantity, tolerance in REPRODUCTION_TOLERANCE.items()
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, default=None)
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("the measurement requires float64")
    args.output.mkdir(parents=True, exist_ok=True)

    digest = sha256(FITTED_ENTRY / "equilibrium.h5")
    if not digest.startswith(FITTED_SHA256_PREFIX):
        raise SystemExit(
            f"equilibrium.h5 digest {digest} does not start with "
            f"{FITTED_SHA256_PREFIX}"
        )
    probe_digest = coil_gap.sha256(SLICE["path"] / "magnetics.h5")
    if not probe_digest.startswith(SLICE["magnetics_sha256_prefix"]):
        raise SystemExit(
            f"magnetics.h5 digest {probe_digest} does not start with "
            f"{SLICE['magnetics_sha256_prefix']}"
        )

    record = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        module=str(Path(__file__).resolve()),
        cwd=str(Path.cwd().resolve()),
        command=" ".join([sys.executable, *sys.argv]),
        device=jax.devices()[0].device_kind,
        phase="reading",
        pins=dict(
            fitted_entry=str(FITTED_ENTRY),
            fitted_equilibrium_sha256=digest,
            fitted_equilibrium_sha256_prefix=FITTED_SHA256_PREFIX,
            fitted_dd_version=FITTED_DD_VERSION,
            fitted_time_slice=FITTED_TIME_SLICE,
            probe_path=str(SLICE["path"]),
            probe_magnetics_sha256=probe_digest,
            dd_version=coil_gap.DD_VERSION,
        ),
    )
    coil_gap.save(args.output / "receipt.json", record)

    fitted = read_fitted(FITTED_ENTRY)
    pf_currents = interpolated_currents(SLICE["path"], SLICE["time"])
    mapping = check_entry_map(fitted, pf_currents)
    groups = divertor_groups(fitted)
    diagnostics = coil_gap.diagnostics(SLICE["path"], SLICE["time"])
    if abs(diagnostics["time_s"] - SLICE["time"]) > 0.01:
        raise SystemExit("the probe copy carries no sample at the fitted time")

    currents = {
        "as_read": as_read_currents(fitted, groups),
        "fitted_divertor_arm_measured": fitted_currents(fitted, groups, "measured"),
        "fitted_divertor_arm_group_mean": fitted_currents(fitted, groups, "group_mean"),
    }
    arms = {key: score_slice(diagnostics, value) for key, value in currents.items()}
    reference = landed_reference()
    reproduction = reproduction_check(arms["as_read"], reference)
    verdict = dict(
        imas_efit_calibrated_rms_mT=IMAS_EFIT_CALIBRATED_RMS_MT,
        imas_efit_gain=IMAS_EFIT_GAIN,
        gain_within_0_15_of_one={
            key: abs(arm["gain"] - 1.0) <= 0.15 for key, arm in arms.items()
        },
        calibrated_rms_below_imas_efit={
            key: arm["calibrated_rms_mT"] < IMAS_EFIT_CALIBRATED_RMS_MT
            for key, arm in arms.items()
        },
    )

    record.update(
        slice=dict(
            label=SLICE["label"],
            time_s=diagnostics["time_s"],
            ip_A=diagnostics["ip_A"],
            magnetics_samples=diagnostics["magnetics_samples"],
            probes=int(arms["as_read"]["probes"]),
            probes_near_radial=int(arms["as_read"]["near_radial"]["n"]),
        ),
        fitted=dict(
            time_s=fitted["time_s"],
            homogeneous_time=fitted["homogeneous"],
            entries=len(fitted["rows"]),
            entry_coils=mapping["coils"],
            entry_rows=[
                dict(
                    index=index,
                    coil=ENTRY_COILS.get(
                        index,
                        "divertor_top" if index in DIVERTOR_ENTRIES["top"]
                        else "divertor_bottom",
                    ),
                    measured_A=row["measured_A"],
                    fitted_A=row["fitted_A"],
                    ratio=row["fitted_A"] / row["measured_A"],
                )
                for index, row in enumerate(fitted["rows"])
            ],
        ),
        divertor=groups,
        divertor_uncertainty_A=max(
            group["fitted_spread_A"] for group in groups.values()
        ),
        currents_A=currents,
        ratio_by_coil=ratio_by_coil(fitted, groups),
        arms=arms,
        reproduction=reproduction,
        verdict=verdict,
    )
    record["phase"] = "complete"
    coil_gap.save(args.output / "receipt.json", record)
    if args.receipt is not None:
        coil_gap.save(args.receipt, record)
    print("ARMS " + json.dumps(arms), flush=True)
    print("VERDICT " + json.dumps(verdict), flush=True)
    print("DONE " + json.dumps({"phase": record["phase"]}), flush=True)


if __name__ == "__main__":
    main()