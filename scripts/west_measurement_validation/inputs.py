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
    census = coil_census()
    currents = coil_currents(time)
    offset = (np.arange(SUBDIVISION) + 0.5) / SUBDIVISION - 0.5
    radius, height, amps = [], [], []
    for coil in census:
        value = currents[coil["name"]]
        grid_r, grid_z = np.meshgrid(
            coil["r"] + offset * coil["dr"], coil["z"] + offset * coil["dz"]
        )
        r, z = grid_r.ravel(), grid_z.ravel()
        radius.append(r)
        height.append(z)
        amps.append(np.full(r.size, value["current"] * coil["nturn"] / r.size))
    return (
        np.concatenate(radius),
        np.concatenate(height),
        np.concatenate(amps),
        {name: value["current"] for name, value in currents.items()},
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
