"""Read the WEST 57410 vacuum slice and rebuild the coil field it was measured in.

Pulse 57410 is the plan's pre-magnetisation case: the central solenoid carries
29 kA per turn (5.7 MA-turns) and the plasma current is zero.  The curated
IMAS slice at 32.0 s is the plasma-free sample (``magnetics.ip`` is zero at the
three samples around it, and -471 kA one second later).

Diagnostics are read from the pulse's ``magnetics`` IDS at the DD pin the
curation manifest names (4.1.0), and the coil currents from ``pf_active``.  The
coil *geometry* is the pinned WEST stray-field census the production external
field has always used (``west-62751-hex.pkl``, verified against its SHA-256 and
against the stored CoilSet profile to 0.11 % by ``west_inputs``), because the
DD describes every PF coil by a single point: the census carries the section
(``dr``, ``dz``, ``turns``) each coil is modelled with.

Only the poloidal field probes are usable at this slice: the ``WEST_BTNG``
entries of ``b_field_pol_probe`` carry 55 more channels whose signals no
projection of the modelled poloidal field explains (a two-parameter fit of all
55 onto ``(B_R, B_Z)`` gives R^2 = 0.008), so the validation set is the 55
``WEST_BPOL`` probes and the 17 flux loops.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle

import imas
import numpy as np

from nova.biot.greens import greens_bz_br, greens_psi

PULSE = 57410
DD_VERSION = "4.1.0"
DATA = Path("/home/ITER/mcintos/Code/imas-efit/tests/data/imas/WEST/57410")
# The archived pulse at the DD version it was written in: the only record of the
# pre-pulse window and of the current ramp, both absent from the curated slice.
ARCHIVE = Path("/home/ITER/tauleil/Public/imasdb/WEST/57410/0")
ARCHIVE_DD_VERSION = "3.42.0"
MANIFEST = Path("/home/ITER/mcintos/Code/imas-efit/tests/data-manifest.json")
MACHINE = Path("/home/ITER/mcintos/Code/imas-efit/tests/data/imas/WEST/machine/dd4-1-0")
CENSUS = Path("/home/ITER/mcintos/.cache/nova-west-stray/hex/west-62751-hex.pkl")
CENSUS_SHA256 = "228e9c7a277e6d16f180cae4566eaadbb4e8df13ae2b49e78a33c53bd5918533"
TIME = 32.0
# Each coil section is resolved by this many filaments per axis.
SUBDIVISION = 6


def _entry():
    return imas.DBEntry(f"imas:hdf5?path={DATA}", "r", dd_version=DD_VERSION)


def diagnostics():
    """Return the probe and flux-loop geometry with their measured signals."""
    entry = _entry()
    try:
        magnetics = entry.get("magnetics")
        times = np.asarray(magnetics.time)
        index = int(np.argmin(np.abs(times - TIME)))
        if abs(times[index] - TIME) > 0.01:
            raise ValueError(f"no sample within 0.01 s of {TIME}")
        ip = np.asarray(magnetics.ip[0].data)
        if abs(ip[index]) > 1.0:
            raise ValueError(
                f"the chosen slice carries {ip[index]} A of plasma current"
            )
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
                    toroidal=not name.startswith("WEST_BPOL"),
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
        pulse=PULSE,
        dd_version=DD_VERSION,
        time_s=float(times[index]),
        ip_A=float(ip[index]),
        probes=probes,
        loops=loops,
    )


def coil_census():
    """Return the pinned coil geometry, refusing a census that changed."""
    digest = hashlib.sha256(CENSUS.read_bytes()).hexdigest()
    if digest != CENSUS_SHA256:
        raise ValueError(f"the coil census digest is {digest}, not the pin")
    with CENSUS.open("rb") as stream:
        data = pickle.load(stream)
    return list(data["coils"])


def coil_currents(time=TIME):
    """Return ``{coil name: current [A]}`` from the pulse's ``pf_active``."""
    entry = _entry()
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        values = {}
        for coil in active.coil:
            name = str(coil.name)
            element = coil.element[0]
            current = np.interp(time, times, np.asarray(coil.current.data))
            turns = float(element.turns_with_sign)
            values[name] = dict(current=float(current), turns=turns)
    finally:
        entry.close()
    return values


def coil_extents(path=DATA, dd_version=DD_VERSION):
    """Return each pf_active coil's declared rectangle centre and extent."""
    entry = imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)
    try:
        active = entry.get("pf_active")
        rows = {}
        for coil in active.coil:
            rectangle = coil.element[0].geometry.rectangle
            rows[str(coil.name)] = dict(
                radius=float(rectangle.r),
                height=float(rectangle.z),
                width=float(rectangle.width),
                depth=float(rectangle.height),
            )
        return rows
    finally:
        entry.close()


def filaments(time=TIME):
    """Return the axisymmetric filament set carrying the PF currents.

    The MMF of each coil is ``current * turns``; a section is resolved by a
    ``SUBDIVISION`` x ``SUBDIVISION`` grid of filaments, each carrying an equal
    share, exactly the quadrature the production external field uses.
    """
    currents = coil_currents(time)
    return filaments_from({name: value["current"] for name, value in currents.items()})


def filament_offsets(extent="as_built"):
    """Return the element-centre offsets of the ``SUBDIVISION`` filament grid.

    ``"as_built"`` is the production quadrature: six centres at
    ``(k + 1/2)/6 - 1/2``, spanning 5/6 of the rectangle.  ``"full"`` spaces the
    same six centres over the whole rectangle, spanning 6/6.
    """
    if extent == "as_built":
        return (np.arange(SUBDIVISION) + 0.5) / SUBDIVISION - 0.5
    if extent == "full":
        return np.linspace(-0.5, 0.5, SUBDIVISION)
    raise ValueError(f"unknown extent {extent!r}")


def filaments_from(
    currents,
    extent="as_built",
    current_arm="per_turn",
    group_offset=None,
    group_scale=None,
    turn_scale=None,
    census=None,
    group_of=None,
):
    """Return the filament set carrying one current per census coil, in A.

    The mapping is keyed by the census coil name, so a caller can supply a
    current read from any record rather than from the curated slice's sample.
    ``extent`` selects 5/6 or 6/6 of the declared element rectangle.
    ``current_arm`` is ``"per_turn"`` (stored current times the coil's turns) or
    ``"ampere_turns"`` (the stored current read as the total ampere-turns).
    ``group_offset`` and ``group_scale`` apply per group, about the element
    centre for scale; ``turn_scale`` multiplies a group's turns.  All three are
    keyed by the group name that ``group_of`` returns for a coil, and are inert
    when ``group_of`` is not given.
    """
    census = coil_census() if census is None else census
    group_offset = {} if group_offset is None else group_offset
    group_scale = {} if group_scale is None else group_scale
    turn_scale = {} if turn_scale is None else turn_scale
    base = filament_offsets(extent)
    radius, height, amps = [], [], []
    for coil in census:
        value = currents[coil["name"]]
        if group_of is None:
            dr_offset, dz_offset, scale, turns_factor = 0.0, 0.0, 1.0, 1.0
        else:
            group = group_of(coil["name"])
            dr_offset, dz_offset = group_offset.get(group, (0.0, 0.0))
            scale = group_scale.get(group, 1.0)
            turns_factor = turn_scale.get(group, 1.0)
        grid_r, grid_z = np.meshgrid(
            coil["r"] + dr_offset + base * coil["dr"] * scale,
            coil["z"] + dz_offset + base * coil["dz"] * scale,
        )
        r, z = grid_r.ravel(), grid_z.ravel()
        count = r.size
        if current_arm == "per_turn":
            share = value * coil["nturn"] * turns_factor / count
        elif current_arm == "ampere_turns":
            share = value / count
        else:
            raise ValueError(f"unknown current arm {current_arm!r}")
        radius.append(r)
        height.append(z)
        amps.append(np.full(count, share))
    return (
        np.concatenate(radius),
        np.concatenate(height),
        np.concatenate(amps),
        dict(currents),
    )


def evaluate(points, filaments_):
    """Return ``(B_R, B_Z)`` [T] at ``(R, Z)`` points of the filament set."""
    radius, height, amps = filaments_[:3]
    points = np.asarray(points, dtype=np.float64)
    bz, br = greens_bz_br(
        points[:, 0, None], points[:, 1, None], radius[None], height[None]
    )
    return np.column_stack((br @ amps, bz @ amps))


def flux(points, filaments_):
    """Return the poloidal flux ``psi = 2 pi R A_phi`` [Wb] at the points."""
    radius, height, amps = filaments_[:3]
    points = np.asarray(points, dtype=np.float64)
    return (
        greens_psi(points[:, 0, None], points[:, 1, None], radius[None], height[None])
        @ amps
    )


def external_field(filaments_):
    """Return the material solve's external-field callback."""

    def field(points):
        return evaluate(points, filaments_)

    return field


def _archive_entry():
    return imas.DBEntry(f"imas:hdf5?path={ARCHIVE}", "r", dd_version=ARCHIVE_DD_VERSION)


def probe_history():
    """Return the archived probe signals over the whole pulse.

    The archive carries 15 424 ``magnetics`` samples from 1.84 s, so it holds
    the pre-pulse window and the current ramp that the curated slice's 48
    samples begin too late to show.  Its probe positions are identical to the
    curated pulse's (zero distance for every one of the 110 channels), and its
    DD 3.42.0 ``poloidal_angle`` reproduces the curated projection on those
    positions to numerical precision, so the signals are returned in the
    curated poloidal order and are projected with the curated angles.

    A probe whose archived position matches no curated probe raises, rather
    than being dropped: an unmatched channel would silently score 54 probes.
    """
    curated = diagnostics()
    poloidal = [probe for probe in curated["probes"] if not probe["toroidal"]]
    points = np.array([[probe["radius"], probe["height"]] for probe in poloidal])
    entry = _archive_entry()
    try:
        magnetics = entry.get("magnetics")
        times = np.asarray(magnetics.time)
        ip = np.asarray(magnetics.ip[0].data)
        probes = list(magnetics.b_field_pol_probe)
        positions = np.array(
            [[float(probe.position.r), float(probe.position.z)] for probe in probes]
        )
        values = np.array([np.asarray(probe.field.data) for probe in probes])
        loops = list(magnetics.flux_loop)
        loop_points = np.array(
            [[float(loop.position[0].r), float(loop.position[0].z)] for loop in loops]
        )
        loop_values = np.array([np.asarray(loop.flux.data) for loop in loops])
        homogeneous = int(magnetics.ids_properties.homogeneous_time)
    finally:
        entry.close()
    if homogeneous != 1:
        raise ValueError(
            f"the archived magnetics IDS has homogeneous_time={homogeneous}"
        )
    distance = np.sqrt(((points[:, None, :] - positions[None, :, :]) ** 2).sum(axis=-1))
    index = distance.argmin(axis=1)
    if distance.min(axis=1).max() > 1e-9:
        raise ValueError("a curated probe has no archived counterpart")
    if len(set(index.tolist())) != len(poloidal):
        raise ValueError("two curated probes resolve to the same archived channel")
    return dict(
        times=times,
        plasma_current=ip,
        points=points,
        angles=np.array([probe["angle"] for probe in poloidal]),
        measured=values[index],
        loops=loop_points,
        loop_measured=loop_values[loop_index(curated, loop_points)],
    )


def loop_index(curated, loop_points):
    """Return archived flux-loop rows in the curated loop order."""
    target = np.array([[loop["radius"], loop["height"]] for loop in curated["loops"]])
    distance = np.sqrt(
        ((target[:, None, :] - loop_points[None, :, :]) ** 2).sum(axis=-1)
    )
    index = distance.argmin(axis=1)
    if distance.min(axis=1).max() > 1e-9:
        raise ValueError("a curated flux loop has no archived counterpart")
    return index


def current_history():
    """Return the archived ``pf_active`` currents and their time base.

    The record starts at 28.06 s, with every coil already carrying between a
    few tens and a few hundred amperes, and ends at 43.0 s.  Before its first
    sample the coils carry no recorded current and the measured field is at the
    integrator baseline, so the interval is held at zero rather than
    extrapolated; after its last sample no air-core value is defined.
    """
    entry = _archive_entry()
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        names = [str(coil.name) for coil in active.coil]
        currents = np.array([np.asarray(coil.current.data) for coil in active.coil])
    finally:
        entry.close()
    return dict(times=times, names=names, currents=currents)


def source_record():
    """Return the citation and provenance a later reader needs.

    The dataset is imas-efit's curated copy of the WEST archive pulse.  The
    manifest names the upstream source and every curation step, including the
    synthesized ``iron_core`` and B-H table, so both are quoted rather than
    described.
    """
    manifest = json.loads(MANIFEST.read_text())
    row = next(
        entry
        for entry in manifest["input"]["datasets"]
        if entry["target"].endswith("WEST/57410") and entry.get("pulse") == PULSE
    )
    return dict(
        dataset=row["target"],
        description=row["description"],
        dd_version=DD_VERSION,
        upstream=row["provenance"]["source"],
        upstream_dd=row["provenance"]["dd_version_source"],
        iron_core_source=row["provenance"]["iron_core_source"],
        bh_curve_source=row["provenance"]["bh_curve_source"],
        modifications=row["provenance"]["modifications"],
    )
