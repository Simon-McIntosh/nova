"""Score the shared coil-side candidates for the WEST 57410 startup gap.

The probe-gain audit left a coil-proportional misfit: at the pre-plasma slice
nova's as-built air-core model fits the WEST_BPOL probes with a gain near 0.2
after one common offset and gain.  This driver reports, for two startup slices,
how six shared candidates move that calibrated residual and that gain against
nova's air-core model.  It implements the candidate set shared with imas-efit so
the two models can be compared side by side:

1. passive plates, the three ``pf_passive`` loops at their declared positions
   and currents;
2. turns and current definition, the stored coil current read as current per
   turn times the coil's turns (arm a, the as-built path) or as the total
   ampere-turns (arm b);
3. filament extent, the as-built 5/6 of the declared element rectangle against
   the full 6/6, at the same filament count;
4. coil position, a per-group radial and vertical offset scanned over
   ``-20 .. +20`` mm in 2 mm steps, one group at a time;
5. coil size, a per-group scale of the element width and height over
   ``0.80 .. 1.20`` in steps of 0.02;
6. unmodelled conductor, one uniform toroidal current fitted along the copy's
   first-wall contour after the specified combination of 1 to 5.

Nothing under ``nova/`` changes and no solver, law, machine description or
curated datum is touched: every candidate is a scratch arm over the as-built
coil set, and a fitted offset, scale or wall current is a diagnostic.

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

from nova.biot.greens import greens_bz_br  # noqa: E402

from scripts.west_measurement_validation import inputs, measure  # noqa: E402

DD_VERSION = "4.1.0"
SUBDIVISION = inputs.SUBDIVISION

SLICES = {
    "A": dict(
        label="57410",
        path=Path("/home/ITER/mcintos/Code/imas-efit/tests/data/imas/WEST/57410"),
        time=32.000663,
        magnetics_sha256_prefix="f65107c2be6d7029",
    ),
    "B": dict(
        label="57410-fp",
        path=Path("/home/ITER/mcintos/Code/imas-efit/tests/data/imas/WEST/57410-fp"),
        time=32.098967,
        magnetics_sha256_prefix="20fc8816dafaf735",
    ),
}

GROUPS = {
    "central_solenoid": ["A"],
    "divertor": [
        "Divertor_top1_HFS",
        "Divertor_top2_HFS",
        "Divertor_top1_LFS",
        "Divertor_top2_LFS",
        "Divertor_bottom1_HFS",
        "Divertor_bottom2_HFS",
        "Divertor_bottom1_LFS",
        "Divertor_bottom2_LFS",
    ],
    "other_pf": ["Bh", "Bb", "Dh", "Db", "Eh", "Eb", "Fh", "Fb"],
}

POSITION_SCAN_M = [value / 1000.0 for value in range(-20, 21, 2)]
SIZE_SCAN = [round(0.80 + 0.02 * index, 2) for index in range(21)]


def sha256(path):
    """Return the SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def group_of(name):
    """Return the shared candidate group a census coil belongs to."""
    for group, members in GROUPS.items():
        if name in members:
            return group
    raise ValueError(f"coil {name!r} is in no declared group")


def diagnostics(path, time, dd_version=DD_VERSION):
    """Return probe and flux-loop geometry and signals at the nearest sample."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        magnetics = entry.get("magnetics")
        times = np.asarray(magnetics.time)
        index = int(np.argmin(np.abs(times - time)))
        if abs(times[index] - time) > 0.01:
            raise ValueError(f"no magnetics sample within 0.01 s of {time}")
        ip = np.asarray(magnetics.ip[0].data)
        probes = []
        for probe in magnetics.b_field_pol_probe:
            name = str(probe.name)
            probes.append(
                dict(
                    name=name,
                    radius=float(probe.position.r),
                    height=float(probe.position.z),
                    angle=float(probe.poloidal_angle),
                    toroidal_angle=float(probe.toroidal_angle),
                    measured=float(np.asarray(probe.field.data)[index]),
                    toroidal="BPOL" not in name,
                )
            )
        loops = []
        for loop in magnetics.flux_loop:
            loops.append(
                dict(
                    name=str(loop.name),
                    radius=float(loop.position[0].r),
                    height=float(loop.position[0].z),
                    measured=float(np.asarray(loop.flux.data)[index]),
                )
            )
    finally:
        entry.close()
    return dict(
        time_s=float(times[index]),
        magnetics_samples=int(len(times)),
        ip_A=float(ip[index]),
        probes=probes,
        loops=loops,
    )


def coil_currents(path, time, dd_version=DD_VERSION):
    """Return each ``pf_active`` coil's nearest-sample current and its turns."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        index = int(np.argmin(np.abs(times - time)))
        rows = {}
        for coil in active.coil:
            element = coil.element[0]
            rows[str(coil.name)] = dict(
                current=float(np.asarray(coil.current.data)[index]),
                turns=float(element.turns_with_sign),
            )
    finally:
        entry.close()
    return dict(sample_s=float(times[index]), sample_index=index, coils=rows)


def passive_loop_geometry(path, time, dd_version=DD_VERSION):
    """Return each ``pf_passive`` loop's point position and nearest current.

    The curated copy declares every passive element by an outline of two
    identical vertices and an unset ``geometry_type``, so the element has no
    cross-section.  The declared geometry is therefore a point at the plate
    position: the loop is a single axisymmetric filament there, carrying the
    loop current.  That is recorded rather than hidden.
    """
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        passive = entry.get("pf_passive")
        times = np.asarray(passive.time)
        index = int(np.argmin(np.abs(times - time)))
        loops = []
        for loop in passive.loop:
            element = loop.element[0]
            outline = element.geometry.outline
            radius = np.asarray(outline.r)
            height = np.asarray(outline.z)
            if radius.size == 0:
                raise ValueError(f"loop {str(loop.name)!r} declares no geometry")
            loops.append(
                dict(
                    name=str(loop.name),
                    current=float(np.asarray(loop.current.data)[index]),
                    turns=float(element.turns_with_sign),
                    radius=float(np.mean(radius)),
                    height=float(np.mean(height)),
                    outline_vertices=int(radius.size),
                    geometry_type=int(element.geometry.geometry_type),
                )
            )
    finally:
        entry.close()
    return dict(sample_s=float(times[index]), sample_index=index, loops=loops)


def wall_contour(path, dd_version=DD_VERSION):
    """Return the first-wall limiter outline as one closed R-Z polyline."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        wall = entry.get("wall")
        unit = wall.description_2d[0].limiter.unit[0]
        radius = np.asarray(unit.outline.r, dtype=float)
        height = np.asarray(unit.outline.z, dtype=float)
    finally:
        entry.close()
    if radius.size < 3:
        raise ValueError("the first-wall limiter outline is degenerate")
    points = np.column_stack((radius, height))
    if np.allclose(points[0], points[-1]):
        points = points[:-1]
    return points


def element_offsets(extent):
    """Return the filament-centre offsets in units of one declared extent.

    ``"as_built"`` is the production quadrature: six centres at
    ``(k + 1/2)/6 - 1/2``, spanning 5/6 of the rectangle.  ``"full"`` spaces the
    same six centres over the whole rectangle, spanning 6/6.
    """
    if extent == "as_built":
        return (np.arange(SUBDIVISION) + 0.5) / SUBDIVISION - 0.5
    if extent == "full":
        return np.linspace(-0.5, 0.5, SUBDIVISION)
    raise ValueError(f"unknown extent {extent!r}")


def build_filaments(
    currents,
    extent="as_built",
    current_arm="per_turn",
    group_offset=None,
    group_scale=None,
    turn_scale=None,
    census=None,
):
    """Return the axisymmetric filament set of the air-core model.

    ``currents`` maps a census coil name to its stored current in A.  ``extent``
    selects 5/6 or 6/6 of the declared element rectangle.  ``current_arm`` is
    ``"per_turn"`` (as built: stored current times the coil's turns) or
    ``"ampere_turns"`` (the stored current read as the total ampere-turns).
    ``group_offset`` and ``group_scale`` apply per group, about the element
    centre for scale.  ``turn_scale`` multiplies a group's turns, for the
    doubled-turns control.
    """
    census = inputs.coil_census() if census is None else census
    group_offset = {} if group_offset is None else group_offset
    group_scale = {} if group_scale is None else group_scale
    turn_scale = {} if turn_scale is None else turn_scale
    base = element_offsets(extent)
    radius, height, amps = [], [], []
    for coil in census:
        group = group_of(coil["name"])
        dr_offset, dz_offset = group_offset.get(group, (0.0, 0.0))
        scale = group_scale.get(group, 1.0)
        turns = coil["nturn"] * turn_scale.get(group, 1.0)
        width = coil["dr"] * scale
        depth = coil["dz"] * scale
        grid_r, grid_z = np.meshgrid(
            coil["r"] + dr_offset + base * width,
            coil["z"] + dz_offset + base * depth,
        )
        r, z = grid_r.ravel(), grid_z.ravel()
        count = r.size
        if current_arm == "per_turn":
            share = currents[coil["name"]] * turns / count
        elif current_arm == "ampere_turns":
            share = currents[coil["name"]] / count
        else:
            raise ValueError(f"unknown current arm {current_arm!r}")  # noqa: RUF001
        radius.append(r)
        height.append(z)
        amps.append(np.full(count, share))
    return (
        np.concatenate(radius),
        np.concatenate(height),
        np.concatenate(amps),
    )


def plate_filaments(passive):
    """Return the three passive plates as one filament each."""
    radius = np.array([loop["radius"] for loop in passive["loops"]])
    height = np.array([loop["height"] for loop in passive["loops"]])
    amps = np.array([loop["current"] * loop["turns"] for loop in passive["loops"]])
    return radius, height, amps


def concatenate(*filaments):
    """Return the union of several filament sets (the field is linear)."""
    return tuple(
        np.concatenate([item[axis] for item in filaments]) for axis in range(3)
    )


def evaluate(points, filaments):
    """Return ``(B_R, B_Z)`` [T] at the points from the filament set."""
    radius, height, amps = filaments
    points = np.asarray(points, dtype=np.float64)
    bz, br = greens_bz_br(
        points[:, 0, None], points[:, 1, None], radius[None], height[None]
    )
    return np.column_stack((br @ amps, bz @ amps))


def project(points, angles, filaments):
    """Return the projected probe signal of the filament set, in T."""
    return measure.project(evaluate(points, filaments), np.asarray(angles))


def affine_score(prediction, measured):
    """Return raw and common-calibrated RMS, the best gain, and its error."""
    prediction = np.asarray(prediction, np.float64)
    measured = np.asarray(measured, np.float64)
    count = measured.size
    design = np.column_stack((np.ones(count), prediction))
    coefficients, _, _, _ = np.linalg.lstsq(design, measured, rcond=None)
    fitted = design @ coefficients
    residual = measured - fitted
    degrees = count - 2
    variance = float(residual @ residual / degrees)
    covariance = variance * np.linalg.inv(design.T @ design)
    gain_error = float(np.sqrt(covariance[1, 1]))
    raw = float(np.sqrt(np.mean((measured - prediction) ** 2)))
    return dict(
        raw_rms_mT=raw * 1e3,
        calibrated_rms_mT=float(np.sqrt(np.mean(residual**2))) * 1e3,
        offset_T=float(coefficients[0]),
        gain=float(coefficients[1]),
        gain_error=gain_error,
        probes=int(count),
    )


def criteria_flags(row, reference):
    """Return the two acceptance conditions for one candidate at one slice.

    Both conditions are reported separately and together: the common gain must
    lie within 0.15 of unity, and the calibrated residual must be at most half
    the as-built calibrated residual.  They are descriptive flags, not a cause.
    """
    gain_ok = abs(float(row["gain"]) - 1.0) <= 0.15
    rms_ok = float(row["calibrated_rms_mT"]) <= 0.5 * float(
        reference["calibrated_rms_mT"]
    )
    return dict(
        gain_within_0_15_of_one=gain_ok,
        calibrated_at_most_half_as_built=rms_ok,
        meets_both=gain_ok and rms_ok,
    )


def curvature_fit(values, rms):
    """Return the best value and the curvature uncertainty of scanning ``rms``.

    The scan minimises ``S = N rms^2`` over one parameter; fitting a quadratic
    to ``rms^2`` and reading the vertex and the curvature gives a best value and
    ``sigma = sqrt(rms_min^2 / ((N - 2) * a2))``.
    """
    values = np.asarray(values, np.float64)
    squares = np.asarray(rms, np.float64) ** 2
    design = np.column_stack((np.ones(values.size), values, values**2))
    coefficients, _, _, _ = np.linalg.lstsq(design, squares, rcond=None)
    a0, a1, a2 = (float(value) for value in coefficients)
    if a2 <= 0.0:
        return dict(
            best=None,
            sigma=None,
            quadratic=[a0, a1, a2],
            inside=False,
            identified=False,
        )
    best = -a1 / (2.0 * a2)
    minimum = a0 - a1 * a1 / (4.0 * a2)
    degrees = values.size - 3
    sigma = float(np.sqrt(max(minimum, 0.0) / (degrees * a2))) if degrees > 0 else None
    inside = bool(values.min() <= best <= values.max())
    return dict(
        best=float(best),
        sigma=sigma,
        quadratic=[a0, a1, a2],
        inside=inside,
        identified=inside,
    )


def group_gain(measured, group_field, rest_field):
    """Fit ``measured = offset + gain*group + slope*rest`` and return the rows."""
    design = np.column_stack((np.ones(measured.size), group_field, rest_field))
    coefficients, _, _, _ = np.linalg.lstsq(design, measured, rcond=None)
    residual = measured - design @ coefficients
    degrees = measured.size - 3
    variance = float(residual @ residual / degrees) if degrees > 0 else np.nan
    covariance = variance * np.linalg.inv(design.T @ design)
    return dict(
        offset=float(coefficients[0]),
        gain=float(coefficients[1]),
        gain_error=float(np.sqrt(covariance[1, 1])),
        slope=float(coefficients[2]),
        slope_error=float(np.sqrt(covariance[2, 2])),
        rms_mT=float(np.sqrt(np.mean(residual**2))) * 1e3,
    )


def scan_groups(points, angles, measured, currents, kind, extra=None):
    """Scan one group at a time, on top of ``extra`` filaments if given."""
    """Scan one group at a time and return each group's best offset or scale."""
    rows = {}
    if kind == "radial":
        values = POSITION_SCAN_M
    elif kind == "vertical":
        values = POSITION_SCAN_M
    elif kind == "size":
        values = SIZE_SCAN
    else:
        raise ValueError(f"unknown scan kind {kind!r}")
    for group in GROUPS:
        rms = []
        for value in values:
            if kind == "size":
                offset = None
                scale = {group: value}
            else:
                offset = {group: (value, 0.0) if kind == "radial" else (0.0, value)}
                scale = None
            filaments = build_filaments(
                currents, group_offset=offset, group_scale=scale
            )
            if extra is not None:
                filaments = concatenate(filaments, extra)
            rms.append(
                affine_score(project(points, angles, filaments), measured)[
                    "calibrated_rms_mT"
                ]
            )
        fit = curvature_fit(values, rms)
        best_value = (
            fit["best"]
            if fit["best"] is not None
            else float(values[int(np.argmin(rms))])
        )
        identified = fit["identified"]
        rows[group] = dict(
            kind=kind,
            values=values,
            calibrated_rms_mT=rms,
            best=fit["best"],
            best_value=best_value if identified else (0.0 if kind != "size" else 1.0),
            sigma=fit["sigma"],
            quadratic=fit["quadratic"],
            inside_range=fit["inside"],
            identified=identified,
            rms_range_mT=float(max(rms) - min(rms)),
            rms_min_mT=float(min(rms)),
            rms_max_mT=float(max(rms)),
        )
    return rows


def wall_basis(points, angles, contour):
    """Return the projected field per ampere of one uniform wall-contour current."""
    segments = np.diff(contour, axis=0)
    lengths = np.sqrt((segments**2).sum(axis=1))
    mids = 0.5 * (contour[:-1] + contour[1:])
    total = float(lengths.sum())
    filaments = (
        mids[:, 0],
        mids[:, 1],
        lengths / total,
    )
    return project(points, angles, filaments)


def wall_fit(measured, prediction, basis):
    """Fit ``measured = offset + gain * prediction + current * basis``.

    The common gain is fitted jointly with the unmodelled conductor, so the
    fitted wall current is measured against the arm's calibrated residual
    rather than against the uncalibrated prediction.
    """
    design = np.column_stack((np.ones(measured.size), prediction, basis))
    coefficients, _, _, _ = np.linalg.lstsq(design, measured, rcond=None)
    fitted = design @ coefficients
    residual = measured - fitted
    degrees = measured.size - 3
    variance = float(residual @ residual / degrees)
    covariance = variance * np.linalg.inv(design.T @ design)
    return dict(
        current_A=float(coefficients[2]),
        current_error_A=float(np.sqrt(covariance[2, 2])),
        offset_T=float(coefficients[0]),
        gain=float(coefficients[1]),
        gain_error=float(np.sqrt(covariance[1, 1])),
        residual_rms_mT=float(np.sqrt(np.mean(residual**2))) * 1e3,
    )


def plasma_filament_bound(points, angles, current_A, radius=2.5, height=0.0):
    """Return the projected signal of one toroidal filament at the plasma centre.

    The curated copies carry no ``equilibrium`` IDS, so the centre is the WEST
    configuration's ``rzero`` (2.5 m) at ``plasmaRegionZCoord`` (0).  The
    filament current is the slice's plasma current, so the number bounds the
    field a vacuum model leaves out at the probe set.
    """
    filaments = (
        np.array([radius]),
        np.array([height]),
        np.array([current_A]),
    )
    projected = project(points, angles, filaments)
    return dict(
        radius_m=radius,
        height_m=height,
        current_A=float(current_A),
        projected_rms_mT=float(np.sqrt(np.mean(projected**2))) * 1e3,
        projected_max_mT=float(np.abs(projected).max()) * 1e3,
    )


def slice_row(name, spec, diagnostic, currents_record, passive, contour, base):
    """Return every candidate's score and scan for one slice.

    ``base`` is ``None`` on the active production route.
    """
    currents = {
        key: value["current"] for key, value in currents_record["coils"].items()
    }
    points = measure.probe_points(diagnostic)
    angles = measure.probe_angles(diagnostic)
    measured = np.array(
        [probe["measured"] for probe in diagnostic["probes"] if not probe["toroidal"]]
    )
    plates = plate_filaments(passive)
    plate_prediction = project(points, angles, plates)

    def score_of(filaments):
        return affine_score(project(points, angles, filaments), measured)

    as_built = build_filaments(currents)
    with_plates = concatenate(as_built, plates)
    reference = score_of(as_built)

    candidates = {}
    candidates["as_built"] = reference
    candidates["c1_plates"] = score_of(with_plates)
    candidates["c2_turns_arm_a"] = score_of(
        build_filaments(currents, current_arm="per_turn")
    )
    candidates["c2_turns_arm_b"] = score_of(
        build_filaments(currents, current_arm="ampere_turns")
    )
    candidates["c3_extent_5of6"] = score_of(with_plates)
    candidates["c3_extent_6of6"] = score_of(
        concatenate(build_filaments(currents, extent="full"), plates)
    )

    radial = scan_groups(points, angles, measured, currents, "radial", extra=plates)
    vertical = scan_groups(points, angles, measured, currents, "vertical", extra=plates)
    size = scan_groups(points, angles, measured, currents, "size", extra=plates)

    offsets = {
        group: (
            radial[group]["best_value"] if radial[group]["identified"] else 0.0,
            vertical[group]["best_value"] if vertical[group]["identified"] else 0.0,
        )
        for group in GROUPS
    }
    scales = {
        group: size[group]["best_value"] if size[group]["identified"] else 1.0
        for group in GROUPS
    }
    identified = {
        "radial": [group for group in GROUPS if radial[group]["identified"]],
        "vertical": [group for group in GROUPS if vertical[group]["identified"]],
        "size": [group for group in GROUPS if size[group]["identified"]],
    }

    position_filaments = concatenate(
        build_filaments(currents, group_offset=offsets), plates
    )
    size_filaments = concatenate(build_filaments(currents, group_scale=scales), plates)
    candidates["c4_position"] = dict(
        **score_of(position_filaments), applied_groups=identified["radial"]
    )
    candidates["c5_size"] = dict(
        **score_of(size_filaments), applied_groups=identified["size"]
    )

    basis = wall_basis(points, angles, contour)
    combination_options = {}
    for extent, current_arm in (
        ("as_built", "per_turn"),
        ("full", "per_turn"),
        ("as_built", "ampere_turns"),
        ("full", "ampere_turns"),
    ):
        option = f"plates+{extent}+{current_arm}"
        filaments = concatenate(
            build_filaments(
                currents,
                extent=extent,
                current_arm=current_arm,
                group_offset=offsets,
                group_scale=scales,
            ),
            plates,
        )
        row = score_of(filaments)
        wall = wall_fit(measured, project(points, angles, filaments), basis)
        row["wall_current_A"] = wall["current_A"]
        row["wall_current_error_A"] = wall["current_error_A"]
        row["wall_gain"] = wall["gain"]
        row["wall_gain_error"] = wall["gain_error"]
        row["wall_residual_rms_mT"] = wall["residual_rms_mT"]
        combination_options[option] = row
    chosen = min(
        combination_options,
        key=lambda option: combination_options[option]["calibrated_rms_mT"],
    )
    combination = dict(combination_options[chosen])
    combination["choice"] = chosen
    combination["per_slice_best_choice"] = chosen
    combination["options"] = {
        option: {
            key: row[key]
            for key in (
                "raw_rms_mT",
                "calibrated_rms_mT",
                "gain",
                "gain_error",
                "wall_current_A",
                "wall_current_error_A",
                "wall_gain",
                "wall_gain_error",
                "wall_residual_rms_mT",
            )
        }
        for option, row in combination_options.items()
    }
    c6_filaments = concatenate(
        build_filaments(currents, group_offset=offsets, group_scale=scales), plates
    )
    wall = wall_fit(measured, project(points, angles, c6_filaments), basis)
    candidates["c6_wall"] = dict(
        **score_of(c6_filaments),
        wall_current_A=wall["current_A"],
        wall_current_error_A=wall["current_error_A"],
        wall_gain=wall["gain"],
        wall_gain_error=wall["gain_error"],
        wall_residual_rms_mT=wall["residual_rms_mT"],
    )
    candidates["combination_1_to_5"] = combination

    for label, row in candidates.items():
        row["change_calibrated_rms_mT"] = (
            row["calibrated_rms_mT"] - reference["calibrated_rms_mT"]
        )
        row["change_gain"] = row["gain"] - reference["gain"]

    control = turns_control(points, angles, measured, currents, plates)

    return dict(
        key=name,
        pulse=spec["label"],
        path=str(spec["path"]),
        time_s=diagnostic["time_s"],
        magnetics_samples=diagnostic["magnetics_samples"],
        ip_A=diagnostic["ip_A"],
        pf_active_sample_s=currents_record["sample_s"],
        pf_passive_sample_s=passive["sample_s"],
        probes=int(measured.size),
        probe_positions_unique=int(
            len(
                {
                    (round(p["radius"], 9), round(p["height"], 9))
                    for p in diagnostic["probes"]
                    if not p["toroidal"]
                }
            )
        ),
        currents_A={
            key: value["current"] for key, value in currents_record["coils"].items()
        },
        turns={key: value["turns"] for key, value in currents_record["coils"].items()},
        passive_loops=passive["loops"],
        plates_prediction_max_T=float(np.abs(plate_prediction).max()),
        candidates=candidates,
        scans=dict(radial=radial, vertical=vertical, size=size),
        identified=identified,
        control=control,
        plasma_filament_bound=plasma_filament_bound(points, angles, diagnostic["ip_A"]),
        had_base=base is not None,
    )


def turns_control(points, angles, measured, currents, plates):
    """Double the central-solenoid turns and show the group gain halves.

    ``measured = offset + gain * group + slope * rest`` is fitted with the
    central-solenoid field as ``group``.  Doubling that group's turns doubles
    its field, so the same fit must return half the gain; the ratio is the
    control that the fit can see a scale error.
    """
    solenoid_currents = {
        name: (currents[name] if group_of(name) == "central_solenoid" else 0.0)
        for name in currents
    }
    rest_currents = {
        name: (0.0 if group_of(name) == "central_solenoid" else currents[name])
        for name in currents
    }
    solenoid = project(points, angles, build_filaments(solenoid_currents))
    rest = project(points, angles, concatenate(build_filaments(rest_currents), plates))
    as_built = group_gain(measured, solenoid, rest)

    doubled = project(
        points,
        angles,
        build_filaments(
            solenoid_currents,
            current_arm="per_turn",
            turn_scale={"central_solenoid": 2.0},
        ),
    )
    doubled_gain = group_gain(measured, doubled, rest)
    return dict(
        group="central_solenoid",
        turns_scale=2.0,
        gain=as_built["gain"],
        gain_error=as_built["gain_error"],
        doubled_gain=doubled_gain["gain"],
        doubled_gain_error=doubled_gain["gain_error"],
        ratio=(
            doubled_gain["gain"] / as_built["gain"]
            if as_built.get("gain", 0.0) != 0.0
            else None
        ),
        predicted_ratio=0.5,
        rms_mT=as_built["rms_mT"],
        doubled_rms_mT=doubled_gain["rms_mT"],
    )


def measure_slice(name, spec, base=None):
    """Return the full per-slice candidate record."""
    path = spec["path"]
    digest = sha256(path / "magnetics.h5")
    if not digest.startswith(spec["magnetics_sha256_prefix"]):
        raise ValueError(
            f"{spec['label']}: magnetics.h5 digest {digest} does not start "
            f"with the pin {spec['magnetics_sha256_prefix']}"
        )
    diagnostic = diagnostics(path, spec["time"])
    currents_record = coil_currents(path, spec["time"])
    passive = passive_loop_geometry(path, spec["time"])
    contour = wall_contour(path)
    row = slice_row(name, spec, diagnostic, currents_record, passive, contour, base)
    row["magnetics_sha256"] = digest
    row["wall_contour_points"] = int(contour.shape[0])
    row["wall_contour_length_m"] = float(
        np.sqrt((np.diff(contour, axis=0) ** 2).sum(axis=1)).sum()
    )
    return row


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
        groups=GROUPS,
        position_scan_mm=[round(value * 1e3, 3) for value in POSITION_SCAN_M],
        size_checks=SIZE_SCAN,
        phase="reading",
    )
    save(args.output / "receipt.json", record)

    record["slices"] = {}
    for name, spec in SLICES.items():
        record["slices"][name] = measure_slice(name, spec)
        save(args.output / "receipt.json", record)
        print("SLICE " + json.dumps(record["slices"][name]["candidates"]), flush=True)

    options = list(record["slices"]["A"]["candidates"]["combination_1_to_5"]["options"])
    shared = min(
        options,
        key=lambda option: float(
            np.mean(
                [
                    record["slices"][name]["candidates"]["combination_1_to_5"][
                        "options"
                    ][option]["calibrated_rms_mT"]
                    ** 2
                    for name in record["slices"]
                ]
            )
        ),
    )
    record["combination_choice"] = shared
    record["combination_selection_rule"] = (
        "lowest mean squared calibrated RMS across both slices"
    )
    for name, slice_record in record["slices"].items():
        row = slice_record["candidates"]["combination_1_to_5"]
        row["choice"] = shared
        for key in (
            "raw_rms_mT",
            "calibrated_rms_mT",
            "gain",
            "gain_error",
            "wall_current_A",
            "wall_current_error_A",
            "wall_gain",
            "wall_gain_error",
            "wall_residual_rms_mT",
        ):
            row[key] = row["options"][shared][key]
        reference = slice_record["candidates"]["as_built"]
        for candidate in slice_record["candidates"].values():
            candidate["change_calibrated_rms_mT"] = (
                candidate["calibrated_rms_mT"] - reference["calibrated_rms_mT"]
            )
            candidate["change_gain"] = candidate["gain"] - reference["gain"]
        slice_record["criteria"] = {
            key: criteria_flags(value, reference)
            for key, value in slice_record["candidates"].items()
        }
    record["criteria"] = {
        key: dict(
            slices={
                name: record["slices"][name]["criteria"][key]
                for name in record["slices"]
            },
            meets_both_at_both_slices=all(
                record["slices"][name]["criteria"][key]["meets_both"]
                for name in record["slices"]
            ),
        )
        for key in record["slices"]["A"]["candidates"]
    }
    record["phase"] = "complete"
    save(args.output / "receipt.json", record)
    if args.receipt is not None:
        compact = dict(
            revision=record["revision"],
            module=record["module"],
            cwd=record["cwd"],
            command=record["command"],
            device=record["device"],
            groups=record["groups"],
            position_scan_mm=record["position_scan_mm"],
            size_checks=record["size_checks"],
            combination_choice=record["combination_choice"],
            combination_selection_rule=record["combination_selection_rule"],
            criteria=record["criteria"],
            slices=record["slices"],
        )
        save(args.receipt, compact)
    print("DONE " + json.dumps({"slices": list(record["slices"])}), flush=True)


def save(path, record):
    """Persist a completed row before the next stage starts."""
    path = Path(path)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
