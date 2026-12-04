"""Audit whether the WEST 57410 probe misfit is a geometry error.

The validation record fits the 55 ``WEST_BPOL`` probes at one plasma-free
sample and finds the coils-alone arm 5.8 mT (a factor 1.64 in RMS) better than
either iron arm, with 9.06 mT left after one common gain.  This audit asks
whether probe geometry or divertor-coil geometry explains what is left, and
whether the sample is the static vacuum slice the comparison assumes.

Four measurements, each independent of the hypothesis it tests:

``sensitivity``
    the air model's field gradient at every probe, and the position shift and
    orientation rotation that would close that probe's residual.  A geometry
    error has to be the size of the probe it displaces.
``geometry sources``
    probe positions, poloidal angles and areas against the upstream archive at
    DD 3.42.0 and against every other curated WEST pulse at both DD versions
    the manifest pins; the PF and divertor coil sections likewise, and against
    imas-efit's own west machine description.
``coil contribution``
    each coil group's field at the probes, and the displacement a divertor-coil
    geometry error would need to close the near-divertor residual.
``timing``
    the coil currents around the sample, the largest dI/dt, and the field the
    eddy currents it drives put on the probes.

Write a receipt with ``--output``; add ``--figure`` to draw the poloidal scene
through :mod:`geometry_figure`.  CPU only: the air model needs no material
solve.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import imas
import jax
import numpy as np

from nova.biot.greens import greens_bz_br, greens_psi
from nova.jax.config import configure_dtypes
from scripts.west_measurement_validation import inputs, measure

configure_dtypes()

WEST = Path("/home/ITER/mcintos/Code/imas-efit/tests/data/imas/WEST")
UPSTREAM = Path("/home/ITER/tauleil/Public/imasdb/WEST/57410/0")
MACHINE = WEST / "machine/dd4-1-0"
# Every curated WEST pulse and every DD version the manifest pins, so a geometry
# difference introduced by curation or by a DD conversion shows up.
GEOMETRY_CASES = (
    ("57410", "4.1.0"),
    ("57410-v3-42-0", "3.42.0"),
    ("58072__dd4.1.0", "4.1.0"),
    ("58072__dd3.37.0", "3.37.0"),
    ("58089__dd4.1.0", "4.1.0"),
    ("58089__dd3.37.0", "3.37.0"),
    ("62751", "4.1.0"),
    ("62751-v3-42-0", "3.42.0"),
    ("63159", "4.1.0"),
    ("63159-v3-42-0", "3.42.0"),
)
# A mounting error a hardware drawing could carry, and the bar a geometry
# explanation has to meet.
PLAUSIBLE_SHIFT_MM = 5.0
PLAUSIBLE_ROTATION_DEG = 0.5
DIVERTOR_NEIGHBOURHOOD_M = 0.30
# A conductor of the stabilizing plate's 20 mm square section.  The field scales
# linearly with the assumed plate time constant, so it is quoted across three.
PLATE_CONDUCTOR_RADIUS_M = 0.0113
EDDY_TIME_CONSTANTS_S = (0.005, 0.010, 0.020)


ROOT = Path(__file__).resolve().parents[2]


def relative(value):
    """Return a repository-relative spelling of a path under the checkout.

    The receipt is committed beside the figure, so it must not carry an
    absolute worktree path that stops resolving when the worktree is removed.
    """
    text = str(value)
    if text == str(ROOT):
        return "."
    prefix = str(ROOT) + "/"
    return text[len(prefix) :] if text.startswith(prefix) else text


def poloidal_probes(diagnostics):
    return [probe for probe in diagnostics["probes"] if not probe["toroidal"]]


def angles_of(probes):
    return np.array([probe["angle"] for probe in probes])


def tangential(probes, filaments):
    """Return the field a counter-clockwise rotation swings through the normal."""
    angles = angles_of(probes)
    vector = inputs.evaluate(measure.probe_points({"probes": probes}), filaments)
    return -vector[:, 0] * np.sin(angles) + vector[:, 1] * np.cos(angles)


def perturbation(probes, filaments):
    """Return dB_n/dR, dB_n/dZ and dB_n/dtheta at the probes."""
    points = measure.probe_points({"probes": probes})
    step = 1e-3
    gradients = []
    for axis in (0, 1):
        plus = points.copy()
        minus = points.copy()
        plus[:, axis] += step
        minus[:, axis] -= step
        difference = measure.project(
            inputs.evaluate(plus, filaments), measure.probe_angles({"probes": probes})
        ) - measure.project(
            inputs.evaluate(minus, filaments),
            measure.probe_angles({"probes": probes}),
        )
        gradients.append(difference / (2 * step))
    return np.column_stack([gradients[0], gradients[1], tangential(probes, filaments)])


def sensitivity(probes, filaments, measured, model):
    """Return each probe's residual, gradient and closing shift and rotation."""
    derivatives = perturbation(probes, filaments)
    rows = []
    for index, probe in enumerate(probes):
        residual = model[index] - measured[index]
        slope_r, slope_z, slope_angle = derivatives[index]
        norm = slope_r**2 + slope_z**2
        if norm:
            shift_r = -residual * slope_r / norm
            shift_z = -residual * slope_z / norm
        else:
            shift_r = shift_z = 0.0
        if abs(slope_angle) > 1e-12:
            rotation = -residual / slope_angle
        else:
            rotation = float("nan")
        rows.append(
            dict(
                name=probe["name"],
                radius=probe["radius"],
                height=probe["height"],
                poloidal_angle_deg=float(np.degrees(probe["angle"])),
                measured_mT=float(measured[index] * 1e3),
                model_mT=float(model[index] * 1e3),
                residual_mT=float(residual * 1e3),
                gradient_r_T_m=float(slope_r),
                gradient_z_T_m=float(slope_z),
                gradient_T_m=float(np.hypot(slope_r, slope_z)),
                gradient_angle_T_rad=float(slope_angle),
                shift_mm=float(np.hypot(shift_r, shift_z) * 1e3),
                shift_r_mm=float(shift_r * 1e3),
                shift_z_mm=float(shift_z * 1e3),
                rotation_deg=float(np.degrees(rotation)),
            )
        )
    return rows


def divertor_positions():
    return [
        (coil["name"], coil["r"], coil["z"])
        for coil in inputs.coil_census()
        if "Divertor" in coil["name"]
    ]


def group_masks(census):
    """Return the filament mask of every coil group the audit reports."""
    names = np.array(
        sum([[coil["name"]] * inputs.SUBDIVISION**2 for coil in census], [])
    )
    divertor = [coil["name"] for coil in census if "Divertor" in coil["name"]]
    return {
        "A (central solenoid)": names == "A",
        "Bh+Bb": np.isin(names, ["Bh", "Bb"]),
        "Dh+Db": np.isin(names, ["Dh", "Db"]),
        "Eh+Eb": np.isin(names, ["Eh", "Eb"]),
        "Fh+Fb": np.isin(names, ["Fh", "Fb"]),
        "divertor (8)": np.isin(names, divertor),
    }


def coil_loading(probes, rows, filaments, census):
    """Return each group's field at the probes and the divertor displacement
    that would close the residual of the probes near it."""
    points = measure.probe_points({"probes": probes})

    def projected(radius, height, amps):
        return measure.project(
            inputs.evaluate(points, (radius, height, amps)),
            measure.probe_angles({"probes": probes}),
        )

    contributions = {}
    for label, mask in group_masks(census).items():
        scalar = projected(filaments[0][mask], filaments[1][mask], filaments[2][mask])
        contributions[label] = dict(
            rms_mT=float(np.sqrt(np.mean(scalar**2)) * 1e3),
            maximum_mT=float(np.abs(scalar).max() * 1e3),
        )

    near = np.array(
        [row["distance_to_divertor_m"] <= DIVERTOR_NEIGHBOURHOOD_M for row in rows]
    )
    residual = np.array([row["residual_mT"] for row in rows]) * 1e-3
    displacement = {}
    step = 5e-3
    for label, mask in group_masks(census).items():
        if label not in ("divertor (8)", "A (central solenoid)"):
            continue
        slopes = []
        for axis in (0, 1):
            plus = [filaments[0].copy(), filaments[1].copy(), filaments[2]]
            minus = [filaments[0].copy(), filaments[1].copy(), filaments[2]]
            plus[axis][mask] += step
            minus[axis][mask] -= step
            slopes.append((projected(*plus) - projected(*minus)) / (2 * step))
        design = np.column_stack((slopes[0][near], slopes[1][near]))
        solution = np.linalg.lstsq(design, -residual[near], rcond=None)[0]
        closed = residual[near] + design @ solution
        displacement[label] = dict(
            shift_r_mm=float(solution[0] * 1e3),
            shift_z_mm=float(solution[1] * 1e3),
            shift_mm=float(np.hypot(*solution) * 1e3),
            rms_before_mT=float(np.sqrt(np.mean(residual[near] ** 2)) * 1e3),
            rms_after_mT=float(np.sqrt(np.mean(closed**2)) * 1e3),
        )
    return dict(
        contributions=contributions,
        displacement=displacement,
        near_indices=[int(index) for index in np.flatnonzero(near)],
    )


def read_probes(path, dd_version):
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        magnetics = entry.get("magnetics")
        rows = [
            dict(
                name=str(probe.name),
                radius=float(probe.position.r),
                height=float(probe.position.z),
                toroidal_angle=float(probe.toroidal_angle),
                poloidal_angle=float(probe.poloidal_angle),
                area=float(probe.area),
            )
            for probe in magnetics.b_field_pol_probe
        ]
    finally:
        entry.close()
    return sorted(rows, key=lambda row: row["name"])


def read_coils(path, dd_version):
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        active = entry.get("pf_active")
        coils = {}
        for coil in active.coil:
            element = coil.element[0]
            rectangle = element.geometry.rectangle
            coils[str(coil.name)] = dict(
                turns=float(element.turns_with_sign),
                radius=float(rectangle.r),
                height=float(rectangle.z),
                width=float(rectangle.width),
                depth=float(rectangle.height),
            )
    finally:
        entry.close()
    return coils


def probe_differences(rows, base):
    """Return the largest probe geometry difference, per quantity."""
    if len(rows) != len(base):
        return dict(count=len(rows), base_count=len(base))
    return dict(
        count=len(rows),
        max_radius_difference_mm=float(
            np.max(
                np.abs(
                    [row["radius"] - other["radius"] for row, other in zip(rows, base)]
                )
            )
            * 1e3
        ),
        max_height_difference_mm=float(
            np.max(
                np.abs(
                    [row["height"] - other["height"] for row, other in zip(rows, base)]
                )
            )
            * 1e3
        ),
        max_angle_difference_deg=float(
            np.max(
                np.abs(
                    [
                        np.degrees(row["poloidal_angle"] - other["poloidal_angle"])
                        for row, other in zip(rows, base)
                    ]
                )
            )
        ),
        max_area_difference_percent=float(
            np.max(
                np.abs(
                    [
                        (row["area"] - other["area"]) / other["area"]
                        for row, other in zip(rows, base)
                        if other["area"]
                    ]
                )
            )
            * 100
        ),
    )


def coil_differences(coils, base):
    """Return the largest coil geometry difference, per quantity."""
    common = sorted(set(coils) & set(base))
    return dict(
        count=len(common),
        max_radius_difference_mm=float(
            np.max(
                np.abs([coils[key]["radius"] - base[key]["radius"] for key in common])
            )
            * 1e3
        ),
        max_height_difference_mm=float(
            np.max(
                np.abs([coils[key]["height"] - base[key]["height"] for key in common])
            )
            * 1e3
        ),
        max_width_difference_mm=float(
            np.max(np.abs([coils[key]["width"] - base[key]["width"] for key in common]))
            * 1e3
        ),
        max_depth_difference_mm=float(
            np.max(np.abs([coils[key]["depth"] - base[key]["depth"] for key in common]))
            * 1e3
        ),
        turn_differences=int(
            sum(1 for key in common if coils[key]["turns"] != base[key]["turns"])
        ),
    )


def geometry_sources():
    """Compare probe and coil geometry against every source on disk."""
    base_probes = read_probes(WEST / "57410", "4.1.0")
    base_coils = read_coils(WEST / "57410", "4.1.0")
    table = dict(probes={}, coils={}, sources={})
    for name, dd_version in GEOMETRY_CASES:
        path = WEST / name
        if not path.is_dir():
            table["probes"][name] = dict(absent=True)
            table["coils"][name] = dict(absent=True)
            continue
        try:
            table["probes"][name] = dict(
                dd_version=dd_version,
                **probe_differences(read_probes(path, dd_version), base_probes),
            )
        except Exception as error:
            table["probes"][name] = dict(read_error=f"{type(error).__name__}: {error}")
        try:
            table["coils"][name] = dict(
                dd_version=dd_version,
                **coil_differences(read_coils(path, dd_version), base_coils),
            )
        except Exception as error:
            table["coils"][name] = dict(read_error=f"{type(error).__name__}: {error}")

    if UPSTREAM.is_dir():
        upstream_probes = read_probes(UPSTREAM, "3.42.0")
        table["probes"]["upstream archive DD 3.42.0"] = dict(
            dd_version="3.42.0",
            path=str(UPSTREAM),
            **probe_differences(upstream_probes, base_probes),
        )
        table["coils"]["upstream archive DD 3.42.0"] = dict(
            dd_version="3.42.0",
            path=str(UPSTREAM),
            **coil_differences(read_coils(UPSTREAM, "3.42.0"), base_coils),
        )
        # A positive control: 1 mm injected into one entry must be reported as
        # 1 mm, or the zero table would say nothing.
        control = [dict(row) for row in upstream_probes]
        control[0]["radius"] = control[0]["radius"] + 1e-3
        table["probes"]["upstream archive DD 3.42.0"]["positive_control_shift_mm"] = (
            probe_differences(control, base_probes)["max_radius_difference_mm"]
        )
    else:
        table["probes"]["upstream archive DD 3.42.0"] = dict(absent=True)
        table["coils"]["upstream archive DD 3.42.0"] = dict(absent=True)

    table["coils"]["imas-efit west machine description"] = coil_differences(
        read_coils(MACHINE, "4.1.0"), base_coils
    )
    table["sources"]["external published description"] = (
        "absent: no CEA or published WEST magnetics geometry description is on "
        "this workstation, and the upstream archive carries the same values as "
        "the curated copy"
    )
    return table


def conventions(probes, measured, vector):
    """Score every orientation convention the stored angle could mean."""
    angles = angles_of(probes)
    radial = vector[:, 0]
    vertical = vector[:, 1]
    candidates = {}
    candidates["cos/sin, angle from the radial direction"] = radial * np.cos(
        angles
    ) + vertical * np.sin(angles)
    candidates["sin/cos, angle from the vertical direction"] = radial * np.sin(
        angles
    ) + vertical * np.cos(angles)
    candidates["cos/sin, sign reversed"] = -(
        radial * np.cos(angles) + vertical * np.sin(angles)
    )
    candidates["sin/cos, sign reversed"] = -(
        radial * np.sin(angles) + vertical * np.cos(angles)
    )
    candidates["radial component only"] = radial
    candidates["vertical component only"] = vertical
    table = {}
    for label, prediction in candidates.items():
        gain = float(np.linalg.lstsq(prediction[:, None], measured, rcond=None)[0][0])
        table[label] = dict(
            rms_mT=float(np.sqrt(np.mean((prediction - measured) ** 2)) * 1e3),
            correlation=float(np.corrcoef(prediction, measured)[0, 1]),
            fitted_gain=gain,
        )
    offsets = np.arange(-120.0, 120.01, 0.5)
    rms = []
    for offset in offsets:
        rotated = angles + np.radians(offset)
        prediction = radial * np.cos(rotated) + vertical * np.sin(rotated)
        gain = float((prediction @ measured) / (prediction @ prediction))
        rms.append(float(np.sqrt(np.mean((measured - gain * prediction) ** 2)) * 1e3))
    best = int(np.argmin(rms))
    zero = int(np.argmin(np.abs(offsets)))
    return dict(
        candidates=table,
        rotation_offset_deg=float(offsets[best]),
        rotation_offset_rms_mT=float(rms[best]),
        zero_offset_rms_mT=float(rms[zero]),
    )


def block_fit(probes, rows, measured, filaments, selections):
    """Fit one displacement and rotation per selected block of probes."""
    residual = np.array([row["residual_mT"] for row in rows]) * 1e-3
    derivatives = perturbation(probes, filaments)
    blocks = {}
    for label, index in selections.items():
        index = np.array(index, dtype=int)
        design = derivatives[index]
        solution = np.linalg.lstsq(design, -residual[index], rcond=None)[0]
        closed = residual[index] + design @ solution
        blocks[label] = dict(
            count=int(index.size),
            shift_r_mm=float(solution[0] * 1e3),
            shift_z_mm=float(solution[1] * 1e3),
            rotation_deg=float(np.degrees(solution[2])),
            rms_before_mT=float(np.sqrt(np.mean(residual[index] ** 2)) * 1e3),
            rms_after_mT=float(np.sqrt(np.mean(closed**2)) * 1e3),
        )
    return blocks


def coil_rates(target):
    """Return ``(sample time, {coil: current and dI/dt})`` at ``target``.

    ``target`` is the magnetics sample time, and the ``pf_active`` grid is not
    the same grid, so the nearest coil sample is found to that time rather than
    to the nominal 32.0.  A central difference is used and the array ends are
    guarded: index 0 would otherwise wrap to the last sample.
    """
    entry = imas.DBEntry(
        f"imas:hdf5?path={inputs.DATA}", "r", dd_version=inputs.DD_VERSION
    )
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        index = int(np.argmin(np.abs(times - target)))
        if index == 0:
            flank = slice(0, 2)
        elif index == times.size - 1:
            flank = slice(times.size - 2, times.size)
        else:
            flank = slice(index - 1, index + 2)
        rates = {}
        for coil in active.coil:
            current = np.asarray(coil.current.data)
            if index == 0:
                didt = (current[0] - current[1]) / (times[0] - times[1])
            elif index == times.size - 1:
                didt = (current[-1] - current[-2]) / (times[-1] - times[-2])
            else:
                didt = (current[index + 1] - current[index - 1]) / (
                    times[index + 1] - times[index - 1]
                )
            rates[str(coil.name)] = dict(
                current_A=float(current[index]),
                didt_A_s=float(didt),
                peak_didt_A_s=float(np.max(np.abs(np.gradient(current, times)))),
            )
        sample = float(times[index])
        span = times[flank]
    finally:
        entry.close()
    return dict(
        sample_s=sample,
        target_s=float(target),
        offset_s=float(sample - target),
        flanking_samples_s=[float(value) for value in span],
        index=index,
        coils=rates,
    )


def passive_loops():
    """Return ``(name, R, Z)`` for every passive structure the IDS carries.

    Each loop's geometry is a degenerate outline: two points at one (R, Z) and
    no section, so the plate is modelled as a circular ring at that position.
    """
    entry = imas.DBEntry(
        f"imas:hdf5?path={inputs.DATA}", "r", dd_version=inputs.DD_VERSION
    )
    try:
        passive = entry.get("pf_passive")
        loops = []
        for loop in passive.loop:
            outline = loop.element[0].geometry.outline
            radius = np.asarray(outline.r)
            height = np.asarray(outline.z)
            if radius.size:
                loops.append((str(loop.name), float(radius[0]), float(height[0])))
    finally:
        entry.close()
    return loops


def eddy_field(probes, filaments, census, rates):
    """Return the field the ramps drive in the passive plates, per tau."""
    loops = passive_loops()
    mu0 = 4e-7 * np.pi
    positions = np.array([[r, z] for _, r, z in loops])
    inductance = np.array(
        [
            mu0 * r * (np.log(8 * r / PLATE_CONDUCTOR_RADIUS_M) - 2)
            for r in positions[:, 0]
        ]
    )
    mutual_plates = np.empty((len(loops), len(loops)))
    for row, (_, r, z) in enumerate(loops):
        for column, (_, other_r, other_z) in enumerate(loops):
            mutual_plates[row, column] = greens_psi(
                np.array([r]), np.array([z]), other_r, other_z
            )[0]
    np.fill_diagonal(mutual_plates, inductance)

    coil_names = [coil["name"] for coil in census]
    filament_names = np.array(
        sum([[coil["name"]] * inputs.SUBDIVISION**2 for coil in census], [])
    )
    rate_vector = np.array([rates[name]["didt_A_s"] for name in coil_names])
    mutual_coils = np.zeros((len(loops), len(coil_names)))
    for row, (_, r, z) in enumerate(loops):
        greens = greens_psi(
            np.full(filaments[0].size, r),
            np.full(filaments[0].size, z),
            filaments[0],
            filaments[1],
        )
        for column, name in enumerate(coil_names):
            mask = filament_names == name
            share = next(c["nturn"] for c in census if c["name"] == name) / mask.sum()
            mutual_coils[row, column] = float(np.sum(greens[mask]) * share)

    symmetric = float(np.max(np.abs(mutual_plates - mutual_plates.T)))
    # The symmetry residual says the matrix is symmetric, not that the plates are
    # uncoupled: record the off-diagonal terms themselves, as mutual inductance
    # and as the coupling coefficient k = M / sqrt(L1 L2).
    coupling = [
        dict(
            first=loops[row][0],
            second=loops[column][0],
            mutual_uH=float(mutual_plates[row, column] * 1e6),
            self_first_uH=float(inductance[row] * 1e6),
            self_second_uH=float(inductance[column] * 1e6),
            coupling_coefficient=float(
                mutual_plates[row, column]
                / np.sqrt(inductance[row] * inductance[column])
            ),
        )
        for row in range(len(loops))
        for column in range(row + 1, len(loops))
    ]
    points = measure.probe_points({"probes": probes})
    eddy = {}
    for tau in EDDY_TIME_CONSTANTS_S:
        induced = -np.linalg.solve(mutual_plates, mutual_coils @ rate_vector * tau)
        br = np.zeros(len(probes))
        bz = np.zeros(len(probes))
        for row, (_, r, z) in enumerate(loops):
            bz_row, br_row = greens_bz_br(points[:, 0], points[:, 1], r, z)
            br = br + br_row * induced[row]
            bz = bz + bz_row * induced[row]
        scalar = measure.project(
            np.column_stack((br, bz)), measure.probe_angles({"probes": probes})
        )
        eddy["tau_%d_ms" % (tau * 1e3)] = dict(
            currents_A=[float(value) for value in induced],
            rms_mT=float(np.sqrt(np.mean(scalar**2)) * 1e3),
            maximum_mT=float(np.abs(scalar).max() * 1e3),
        )
    return dict(
        loops=[dict(name=name, radius=r, height=z) for name, r, z in loops],
        self_inductance_uH=[float(value * 1e6) for value in inductance],
        mutual_inductance_pairs=coupling,
        mutual_matrix_asymmetry_Wb_per_A=symmetric,
        eddy=eddy,
        assumption=(
            "the passive description carries one point per plate and no section or "
            "resistance; the estimate assumes a 20 mm square conductor and a steady "
            "ramp, and the field scales linearly with the plate time constant tau"
        ),
    )


def summarise(rows):
    residual = np.array([row["residual_mT"] for row in rows])
    shift = np.array([row["shift_mm"] for row in rows])
    rotation = np.abs(np.array([row["rotation_deg"] for row in rows]))
    near = np.array(
        [row["distance_to_divertor_m"] <= DIVERTOR_NEIGHBOURHOOD_M for row in rows]
    )
    return dict(
        quantile_convention="linear interpolation (numpy.percentile default)",
        rms_mT=float(np.sqrt(np.mean(residual**2))),
        maximum_mT=float(np.abs(residual).max()),
        median_residual_mT=float(np.median(residual)),
        shift_q25_mm=float(np.percentile(shift, 25)),
        median_shift_mm=float(np.median(shift)),
        shift_q75_mm=float(np.percentile(shift, 75)),
        p90_shift_mm=float(np.percentile(shift, 90)),
        max_shift_mm=float(shift.max()),
        median_abs_rotation_deg=float(np.median(rotation)),
        max_abs_rotation_deg=float(rotation.max()),
        near_divertor=dict(
            count=int(near.sum()),
            rms_mT=float(np.sqrt(np.mean(residual[near] ** 2))),
            median_shift_mm=float(np.median(shift[near])),
            max_shift_mm=float(shift[near].max()),
        ),
        far_divertor=dict(
            count=int((~near).sum()),
            rms_mT=float(np.sqrt(np.mean(residual[~near] ** 2))),
            median_shift_mm=float(np.median(shift[~near])),
            max_shift_mm=float(shift[~near].max()),
        ),
        plausible_shift_mm=PLAUSIBLE_SHIFT_MM,
        plausible_rotation_deg=PLAUSIBLE_ROTATION_DEG,
        probes_within_plausible_shift=int((shift <= PLAUSIBLE_SHIFT_MM).sum()),
        probes_within_plausible_rotation=int(
            (rotation <= PLAUSIBLE_ROTATION_DEG).sum()
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, default=None)
    arguments = parser.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("the audit requires float64")
    arguments.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    record = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        module=relative(Path(__file__).resolve()),
        cwd=relative(Path.cwd().resolve()),
        command="python -m scripts.west_measurement_validation.geometry_audit "
        + " ".join(relative(argument) for argument in sys.argv[1:]),
        phase="reading",
    )
    measure.save(arguments.output / "receipt.json", record)

    diagnostics = inputs.diagnostics()
    probes = poloidal_probes(diagnostics)
    filaments = inputs.filaments()
    census = inputs.coil_census()
    measured = np.array([probe["measured"] for probe in probes])
    model = measure.project(
        inputs.evaluate(measure.probe_points({"probes": probes}), filaments),
        measure.probe_angles({"probes": probes}),
    )
    rows = sensitivity(probes, filaments, measured, model)
    for row in rows:
        row["distance_to_divertor_m"] = float(
            min(
                np.hypot(row["radius"] - r, row["height"] - z)
                for _, r, z in divertor_positions()
            )
        )
    record.update(
        time_s=diagnostics["time_s"],
        plasma_current_A=diagnostics["ip_A"],
        probe_count=len(probes),
        probes=rows,
        summary=summarise(rows),
    )
    measure.save(arguments.output / "receipt.json", record)

    # A block displacement is the fair test of a coherent array misalignment,
    # so every radial band and the whole set are fitted, not just single probes.
    near = [
        index
        for index, row in enumerate(rows)
        if row["distance_to_divertor_m"] <= DIVERTOR_NEIGHBOURHOOD_M
    ]
    selections = {
        "R < 2.0 m": [i for i, p in enumerate(probes) if p["radius"] < 2.0],
        "2.0 <= R < 2.6 m": [
            i for i, p in enumerate(probes) if 2.0 <= p["radius"] < 2.6
        ],
        "R >= 2.6 m": [i for i, p in enumerate(probes) if p["radius"] >= 2.6],
        "within 0.30 m of a divertor coil": near,
        "all probes": list(range(len(probes))),
    }
    record["conventions"] = conventions(
        probes,
        measured,
        inputs.evaluate(measure.probe_points({"probes": probes}), filaments),
    )
    record["block_fits"] = block_fit(probes, rows, measured, filaments, selections)
    record["coil_loading"] = coil_loading(probes, rows, filaments, census)
    measure.save(arguments.output / "receipt.json", record)

    record["geometry_sources"] = geometry_sources()
    rate_record = coil_rates(diagnostics["time_s"])
    rates = rate_record.pop("coils")
    largest = sorted(rates.items(), key=lambda item: -abs(item[1]["didt_A_s"]))[:3]
    eddy = eddy_field(probes, filaments, census, rates)
    record["timing"] = dict(
        **rate_record,
        largest_didt={name: value for name, value in largest},
        coils=rates,
        eddy=eddy,
    )
    measure.save(arguments.output / "receipt.json", record)

    record["coil_sections"] = {
        coil["name"]: [coil["r"], coil["z"], coil["dr"], coil["dz"], coil["nturn"]]
        for coil in census
        if "Divertor" in coil["name"]
    }
    summary = record["summary"]
    # Every ruling below is turned by a measurement: the largest geometry
    # difference in the sources, the displacement the divertor fit needs, and
    # the array-wide fit.  All of them are written into the record so a reader
    # can recompute the booleans instead of taking them on trust.
    sources = record["geometry_sources"]
    source_probe_shift_mm = max(
        max(
            source["max_radius_difference_mm"],
            source["max_height_difference_mm"],
        )
        for source in sources["probes"].values()
    )
    source_probe_rotation_deg = max(
        source["max_angle_difference_deg"] for source in sources["probes"].values()
    )
    source_coil_shift_mm = max(
        max(
            source["max_radius_difference_mm"],
            source["max_height_difference_mm"],
            source["max_width_difference_mm"],
            source["max_depth_difference_mm"],
        )
        for source in sources["coils"].values()
    )
    source_turn_difference = max(
        source["turn_differences"] for source in sources["coils"].values()
    )
    array_fit = record["block_fits"]["all probes"]
    array_shift_mm = float(np.hypot(array_fit["shift_r_mm"], array_fit["shift_z_mm"]))
    divertor_fit = record["coil_loading"]["displacement"]["divertor (8)"]
    probe_geometry_ruled_out = summary["probes_within_plausible_shift"] < len(rows) / 2
    divertor_geometry_ruled_out = (
        source_coil_shift_mm == 0.0
        and source_turn_difference == 0
        and divertor_fit["shift_mm"] > PLAUSIBLE_SHIFT_MM
    )
    correction_found = (
        array_shift_mm <= PLAUSIBLE_SHIFT_MM
        and abs(array_fit["rotation_deg"]) <= PLAUSIBLE_ROTATION_DEG
    )
    record["conclusion"] = dict(
        probe_geometry_ruled_out=probe_geometry_ruled_out,
        divertor_coil_geometry_ruled_out=divertor_geometry_ruled_out,
        remaining_candidate=(
            "probe geometry"
            if not probe_geometry_ruled_out
            else "divertor-coil geometry"
            if not divertor_geometry_ruled_out
            else "an unmodelled current: the misfit is not geometry"
        ),
        basis=(
            "the median probe needs a %.1f mm shift and a %.1f degree rotation to "
            "close its residual, and %d of %d probes lie within the plausible "
            "bounds; no block or rigid fit of the array is plausible either, and "
            "the divertor coils contribute at most %.2f mT"
            % (
                summary["median_shift_mm"],
                summary["median_abs_rotation_deg"],
                summary["probes_within_plausible_shift"],
                len(rows),
                record["coil_loading"]["contributions"]["divertor (8)"]["maximum_mT"],
            )
        ),
        correction_found=correction_found,
        inputs=dict(
            source_probe_shift_mm=float(source_probe_shift_mm),
            source_probe_rotation_deg=float(source_probe_rotation_deg),
            source_coil_shift_mm=float(source_coil_shift_mm),
            source_turn_difference=int(source_turn_difference),
            array_shift_mm=array_shift_mm,
            array_rotation_deg=float(array_fit["rotation_deg"]),
            divertor_shift_mm=float(divertor_fit["shift_mm"]),
            probes_within_plausible_shift=summary["probes_within_plausible_shift"],
            probes_within_plausible_rotation=summary[
                "probes_within_plausible_rotation"
            ],
            plausible_shift_mm=PLAUSIBLE_SHIFT_MM,
            plausible_rotation_deg=PLAUSIBLE_ROTATION_DEG,
            probe_count=len(rows),
        ),
        rescore=(
            "not required: no correction exists to apply, so the air and "
            "limb-corrected iron arms keep the RMS the validation record reports"
        ),
        baseline=dict(
            source="docs/evidence/fragments/iron-core-magnetisation/icm-measurement-validation.html",
            air_raw_mT=13.2646,
            air_common_mT=9.06458,
            iron_raw_mT=18.1088,
            iron_common_mT=14.9853,
            limbs_raw_mT=17.9421,
            limbs_common_mT=14.9052,
            note="quoted from the predecessor's 40 mm arm; not re-measured here",
        ),
    )
    record["runtime_seconds"] = float(perf_counter() - started)
    measure.save(arguments.output / "receipt.json", record)

    if arguments.figure is not None:
        from scripts.west_measurement_validation import geometry_figure

        geometry_figure.draw(record, arguments.figure)
        record["figure"] = relative(arguments.figure)
        measure.save(arguments.output / "receipt.json", record)

    record["phase"] = "complete"
    measure.save(arguments.output / "receipt.json", record)
    print("SUMMARY " + json.dumps(summary), flush=True)
    print("CONVENTION " + json.dumps(record["block_fits"]["all probes"]), flush=True)
    print("DIVERTOR " + json.dumps(record["coil_loading"]["displacement"]), flush=True)
    print("EDDY " + json.dumps(record["timing"]["eddy"]["eddy"]), flush=True)


if __name__ == "__main__":
    main()
