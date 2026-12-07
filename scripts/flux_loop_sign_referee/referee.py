"""Measure nova's loop-flux sign against four machines' stored flux loops.

Four machines, one method.  For WEST 57410, ITER 130506, AUG 17151 and TCV
77549 the referee predicts the poloidal flux at every stored ``flux_loop``
position from that copy's own ``pf_active`` currents (air core, with the
landed 40 mm iron solution added for WEST only) and, where the copy carries a
toroidal current density, from its own plasma, then compares the prediction
with the stored loop signal.

The comparison is gauge-free where the loop set allows it.  A single-position
loop is a full toroidal loop and its flux is ``psi`` at that point, which
carries an unknown constant; a partial loop is a closed polyline and its flux
of the angle-weighted ``psi`` difference cancels that constant.  Both the
through-origin and the centred scale are reported.

Nothing here adopts another code's sign as the reference.  Each copy is
compared with a prediction built from that same copy's own coils and plasma,
in the frame that copy declares, and the measured sign of the scale is what
places its values in a COCOS frame.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from functools import lru_cache
from pathlib import Path

import h5py
import imas
import numpy as np
from imas import dd_zip
from scipy.interpolate import RegularGridInterpolator

from nova.biot.greens import greens_psi
from nova.io.sourcemap import dd_equilibrium_convention
from nova.jax.config import configure_dtypes

configure_dtypes()

# Each coil section is resolved by this many filaments per axis, the same
# quadrature the production WEST external field uses.
SUBDIVISION = 6
CHUNK = 512

IMAS_EFIT = Path("/home/ITER/mcintos/Code/imas-efit")

WEST_IRON_SOLUTION = Path(
    "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
    "r-20261114T144536248146-icm-measurement-validation/"
    "evidence/uniform-0.04/solution.pkl"
)

# The COCOS a container's DD version declares is owned by nova.io.sourcemap,
# which refuses a version it has no convention for.  Reading it through that
# function keeps this referee agreed with the module that states the rule: DD 3
# carries COCOS 11 and DD 4 carries COCOS 17, and the conversion negates every
# flux-like field, so the same pulse's loop value differs by exactly -1 between
# a DD 3 copy and a DD 4 copy unless a curation transform has undone the flip.

COPIES = [
    dict(
        machine="WEST",
        role="curated",
        path=IMAS_EFIT / "tests/data/imas/WEST/57410",
        dd_version="4.1.0",
        values_cocos=17,
        basis=(
            "no flux-loop transform in the curation manifest; the container is "
            "DD 4.1.0 (COCOS 17), and the local DD 3.42.0 copy "
            "WEST/57410-v3-42-0 carries the exact negative of these values"
        ),
        iron=True,
    ),
    dict(
        machine="WEST",
        role="dd3",
        path=IMAS_EFIT / "tests/data/imas/WEST/57410-v3-42-0",
        dd_version="3.42.0",
        values_cocos=11,
        basis=(
            "DD 3.42.0 native copy of the same pulse; measured to be the exact "
            "negative of the curated copy, which pins the conversion's flip"
        ),
        iron=False,
    ),
    dict(
        machine="ITER",
        role="curated",
        path=IMAS_EFIT / "tests/data/imas/ITER/130506",
        dd_version="4.1.0",
        values_cocos=11,
        basis=(
            "manifest correction_note: magnetics.flux_loop.flux.data factor -1 "
            "cancels the DD 3.40.1 -> 4.1.0 conversion reversal, so the net "
            "source-to-curated factor is +1 and the values carry the COCOS-11 "
            "sign inside a COCOS-17 container"
        ),
        iron=False,
    ),
    dict(
        machine="AUG",
        role="source",
        path=Path("/home/ITER/mcintos/public/imasdb/aug/3/17151/3"),
        dd_version="3.41.0",
        values_cocos=11,
        basis="written at DD 3.41.0, whose convention is COCOS 11",
        iron=False,
    ),
    dict(
        machine="AUG",
        role="dd3",
        path=IMAS_EFIT / "tests/data/imas/AUG/17151-v3-41-0",
        dd_version="3.41.0",
        values_cocos=11,
        basis=(
            "DD 3.41.0 native curation with flux_loop_sign_negated; measured to "
            "be the exact negative of the raw source"
        ),
        iron=False,
    ),
    dict(
        machine="AUG",
        role="curated",
        path=IMAS_EFIT / "tests/data/imas/AUG/17151",
        dd_version="4.1.0",
        values_cocos=11,
        basis=(
            "manifest correction_factor -1 on magnetics.flux_loop.flux.data; "
            "measured bit-identical to the raw source, so one negation and the "
            "conversion's flip cancel"
        ),
        iron=False,
    ),
    dict(
        machine="TCV",
        role="source",
        path=Path("/home/ITER/mcintos/public/imasdb/tcv/3/77549/1"),
        dd_version="3.41.0",
        values_cocos=11,
        basis=(
            "declared DD 3.41.0 (COCOS 11); the curation doc for this dataset "
            "names this path the P37 sign-corrected mirror, and the measured "
            "sign places its values in COCOS 17"
        ),
        iron=False,
    ),
    dict(
        machine="TCV",
        role="curated",
        path=IMAS_EFIT / "tests/data/imas/TCV/77549",
        dd_version="4.1.0",
        values_cocos=11,
        basis=(
            "no loop transform declared, and the only declared steps are the Ip copy "
            "and the DD 3.41 -> 4.1.0 conversion; measured to be the exact "
            "negative of the P37 mirror at the same sample, so the delivered "
            "values carry the opposite sign to the source they came from"
        ),
        iron=False,
    ),
]


def _provenance(origin, source_is, note, reachable):
    return dict(
        origin=origin,
        source_is=source_is,
        origin_reachable=reachable,
        note=note,
    )


# Each copy's recorded source, from imas-efit/tests/data-manifest.json.  A
# source under another account's public tree is an upstream original; one under
# mcintos/public is a copy this group made, so its own upstream is not the file
# read here.  Reachability is re-tested when the receipt is written, because an
# account can be retired while a curated copy survives.
PROVENANCE = {
    ("WEST", "curated"): _provenance(
        "/home/ITER/tauleil/Public/imasdb/WEST/57410/0",
        "upstream original (retired account tauleil)",
        "body from the upstream DD 3.42.0 archive converted to DD 4.1.0; "
        "iron_core supplemented from WEST 63159 run 4; pf_active circuits and "
        "supplies synthesised at curate time; no flux-loop transform declared",
        Path("/home/ITER/tauleil/Public/imasdb/WEST/57410/0").is_dir(),
    ),
    ("WEST", "dd3"): _provenance(
        "/home/ITER/tauleil/Public/imasdb/WEST/57410/0",
        "upstream original (retired account tauleil)",
        "native DD 3.42.0 body, no conversion; iron_core and circuits supplied "
        "as for the curated copy",
        Path("/home/ITER/tauleil/Public/imasdb/WEST/57410/0").is_dir(),
    ),
    ("ITER", "curated"): _provenance(
        "/home/ITER/appell/public/imasdb/ITER/3/130506/99",
        "upstream original (retired account appell)",
        "DD 3.40.1 to 4.1.0 conversion with a -1 factor on "
        "magnetics/flux_loop/flux, plus tf sanitising and an Ip rebuild from the "
        "equilibrium grid current",
        Path("/home/ITER/appell/public/imasdb/ITER/3/130506/99").is_dir(),
    ),
    ("AUG", "source"): _provenance(
        "/home/ITER/mcintos/public/imasdb/aug/3/17151/3",
        "our own copy (mcintos public archive)",
        "DD 3.41.0 as written, read here without conversion or sign transform; "
        "the manifest entry names no source above this copy",
        Path("/home/ITER/mcintos/public/imasdb/aug/3/17151/3").is_dir(),
    ),
    ("AUG", "dd3"): _provenance(
        "/home/ITER/mcintos/public/imasdb/aug/3/17151/3",
        "our own copy (mcintos public archive)",
        "DD 3.41.0 native, flux_loop_sign_negated at curation; no conversion",
        Path("/home/ITER/mcintos/public/imasdb/aug/3/17151/3").is_dir(),
    ),
    ("AUG", "curated"): _provenance(
        "/home/ITER/mcintos/public/imasdb/aug/3/17151/3",
        "our own copy (mcintos public archive)",
        "DD 3.41.0 to 4.1.0 conversion with a -1 factor on "
        "magnetics/flux_loop/flux, plus pf_active completion and a core_profiles "
        "kinetic supplement",
        Path("/home/ITER/mcintos/public/imasdb/aug/3/17151/3").is_dir(),
    ),
    ("TCV", "source"): _provenance(
        "/home/ITER/mcintos/public/imasdb/tcv/3/77549/1",
        "our own copy (mcintos P37 mirror)",
        "declared DD 3.41.0 and described by its curation as the P37 "
        "sign-corrected mirror; read here without conversion or sign transform",
        Path("/home/ITER/mcintos/public/imasdb/tcv/3/77549/1").is_dir(),
    ),
    ("TCV", "curated"): _provenance(
        "/home/ITER/mcintos/public/imasdb/tcv/3/77549/1",
        "our own copy (mcintos P37 mirror)",
        "recurated from the P37 mirror with the Ip copied from method[0] and a "
        "DD 3.41.0 to 4.1.0 conversion; no flux-loop sign step declared",
        Path("/home/ITER/mcintos/public/imasdb/tcv/3/77549/1").is_dir(),
    ),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def directory_hashes(directory):
    return {item.name: digest(item) for item in sorted(Path(directory).glob("*.h5"))}


def entry_for(path, dd_version):
    return imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)


def loop_positions(loop):
    return [
        (float(point.r), float(point.z), float(point.phi)) for point in loop.position
    ]


def read_loops(entry):
    """Return loop names, positions and signals from a copy's magnetics IDS."""
    magnetics = entry.get("magnetics")
    times = np.asarray(magnetics.time)
    loops = []
    for loop in magnetics.flux_loop:
        signal_time = np.asarray(loop.flux.time)
        base = signal_time if signal_time.size else times
        if not base.size:
            raise ValueError(f"flux loop {loop.name} has no time base on either level")
        loops.append(
            dict(
                name=str(loop.name),
                type_index=int(loop.type.index) if loop.type.has_value else None,
                positions=loop_positions(loop),
                time=base,
                flux=np.asarray(loop.flux.data),
            )
        )
    ip = None
    ip_time = None
    if len(magnetics.ip):
        ip = np.asarray(magnetics.ip[0].data)
        ip_time = np.asarray(magnetics.ip[0].time)
        if not ip_time.size:
            ip_time = times
    return dict(
        homogeneous_time=int(magnetics.ids_properties.homogeneous_time),
        ids_time=times,
        loops=loops,
        ip=ip,
        ip_time=ip_time,
    )


def read_pf(entry):
    """Return the coils' rectangles, signed turns and current history."""
    active = entry.get("pf_active")
    times = np.asarray(active.time)
    coils = []
    skipped = []
    for coil in active.coil:
        name = str(coil.name)
        current = np.asarray(coil.current.data)
        base = np.asarray(coil.current.time)
        if not base.size:
            base = times
        if not base.size:
            raise ValueError(f"coil {name} has no current time base")
        for index, element in enumerate(coil.element):
            geometry = element.geometry
            if not geometry.rectangle.has_value:
                skipped.append(
                    dict(
                        coil=name,
                        element=index,
                        reason="no rectangle geometry",
                        turns=float(element.turns_with_sign),
                        current_series=(base, current),
                    )
                )
                continue
            rectangle = geometry.rectangle
            coils.append(
                dict(
                    name=name,
                    element=index,
                    radius=float(rectangle.r),
                    height=float(rectangle.z),
                    width=float(rectangle.width),
                    depth=float(rectangle.height),
                    turns=float(element.turns_with_sign),
                    current=current,
                    time=base,
                )
            )
    if not coils:
        raise ValueError("no rectangular coil element was readable")
    return dict(elements=coils, skipped=skipped)


def filaments_at(pf, time):
    """Return the filament set carrying the coils' currents at ``time``."""
    offsets = (np.arange(SUBDIVISION) + 0.5) / SUBDIVISION - 0.5
    radius, height, amps, per_coil = [], [], [], {}
    for element in pf["elements"]:
        current = float(np.interp(time, element["time"], element["current"]))
        grid_r, grid_z = np.meshgrid(
            element["radius"] + offsets * element["width"],
            element["height"] + offsets * element["depth"],
        )
        count = grid_r.size
        radius.append(grid_r.ravel())
        height.append(grid_z.ravel())
        amps.append(np.full(count, current * element["turns"] / count))
        per_coil[element["name"]] = (
            per_coil.get(element["name"], 0.0) + current * element["turns"]
        )
    return dict(
        radius=np.concatenate(radius),
        height=np.concatenate(height),
        amps=np.concatenate(amps),
        total_absolute_mmf_A=float(np.abs(np.array(list(per_coil.values()))).sum()),
        per_coil_A=per_coil,
    )


def psi_at(filaments, points):
    """Return ``psi = 2 pi R A_phi`` [Wb] at ``(R, Z)`` points."""
    points = np.asarray(points, dtype=np.float64)
    total = np.empty(len(points))
    for start in range(0, len(points), CHUNK):
        stop = min(start + CHUNK, len(points))
        total[start:stop] = np.asarray(
            greens_psi(
                points[start:stop, 0, None],
                points[start:stop, 1, None],
                filaments["radius"][None],
                filaments["height"][None],
            )
            @ filaments["amps"]
        ).ravel()
    return total


def vertex_points(loops):
    return np.array([[p[0], p[1]] for loop in loops for p in loop["positions"]])


def assemble(loops, vertex_values):
    """Turn per-vertex ψ into per-loop flux by the closed-polyline functional."""
    out = np.empty(len(loops))
    cursor = 0
    for index, loop in enumerate(loops):
        positions = loop["positions"]
        count = len(positions)
        values = vertex_values[cursor : cursor + count]
        cursor += count
        if count == 1:
            out[index] = values[0]
            continue
        total = 0.0
        for k in range(count):
            following = (k + 1) % count
            total += values[following] * (positions[following][2] - positions[k][2])
        out[index] = total / (2.0 * np.pi)
    return out


def as_grid(values, radius, height):
    """Return a 2-D field as ``(n_radius, n_height)``, else ``None``.

    A DD equilibrium profiles_2d field indexes dim1 (R) first and dim2 (Z)
    second.  A few writers store the transpose; the shape decides.
    """
    if values.shape == (radius.size, height.size):
        return values
    if values.shape == (height.size, radius.size):
        return values.T
    return None


def read_equilibrium(entry, time):
    """Return the nearest equilibrium slice's psi grid and current density."""
    try:
        equilibrium = entry.get("equilibrium")
    except Exception:
        return None
    times = np.asarray(equilibrium.time)
    if not times.size:
        return None
    index = int(np.argmin(np.abs(times - time)))
    profiles = list(equilibrium.time_slice[index].profiles_2d)
    if not profiles:
        return None
    profile = profiles[0]
    radius = np.asarray(profile.grid.dim1)
    height = np.asarray(profile.grid.dim2)
    psi = as_grid(np.asarray(profile.psi), radius, height)
    psi_grid = None
    if psi is not None:
        psi_grid = RegularGridInterpolator(
            (radius, height), psi, bounds_error=False, fill_value=np.nan
        )
    density = None
    for field in ("j_tor", "j_phi"):
        try:
            values = np.asarray(getattr(profile, field))
        except AttributeError:
            continue
        values = as_grid(values, radius, height)
        if values is not None:
            density = dict(field=field, values=values)
            break
    return dict(
        time_s=float(times[index]),
        distance_s=float(abs(times[index] - time)),
        radius=radius,
        height=height,
        psi=psi_grid,
        density=density,
    )


def plasma_filaments(equilibrium):
    """Return the plasma current density as a set of point filaments."""
    if equilibrium is None or equilibrium["density"] is None:
        return None
    radius = equilibrium["radius"]
    height = equilibrium["height"]
    density = equilibrium["density"]["values"]
    grid_r, grid_z = np.meshgrid(radius, height, indexing="ij")
    area = np.abs(np.outer(np.gradient(radius), np.gradient(height)))
    current = density * area
    mask = current != 0.0
    return dict(
        field=equilibrium["density"]["field"],
        radius=grid_r[mask],
        height=grid_z[mask],
        amps=current[mask],
        total_A=float(current.sum()),
        nodes=int(density.size),
        nonzero=int(mask.sum()),
    )


def iron_flux(points):
    with WEST_IRON_SOLUTION.open("rb") as stream:
        solution = pickle.load(stream)
    return np.asarray(solution.bound_currents().psi(np.asarray(points), order=24))


def select_slice(loops, pf, fallback_time):
    """Return the time of the smallest |Ip| sample carrying coil current.

    A tie is an interval of equally valid samples, so the tied run's median
    time is read: that reproduces the landed WEST vacuum slice (32.000663 s)
    from a three-sample zero run rather than picking its first or last sample.
    """
    if loops["ip"] is None or loops["ip"].size == 0:
        if fallback_time is None:
            raise ValueError("no Ip and no fallback time")
        return dict(
            index=None,
            time_s=float(fallback_time),
            ip_A=None,
            tied_samples=0,
            tied_times_s=[],
        )
    ip = loops["ip"]
    ip_time = loops["ip_time"]
    # A sample is only usable when every coil's own current history covers it;
    # otherwise the prediction would hold a coil at its last sample beyond the
    # history's end (the TCV curated pf_active ends 6 ms before the loop
    # signal's last sample).
    alive = np.array(
        [
            all(e["time"].min() <= t <= e["time"].max() for e in pf["elements"])
            and any(
                abs(float(np.interp(t, e["time"], e["current"]))) > 0.0
                for e in pf["elements"]
            )
            for t in ip_time
        ]
    )
    if not alive.any():
        raise ValueError("no sample is covered by every coil's current history")
    candidate = np.where(alive)[0]
    smallest = np.min(np.abs(ip[candidate]))
    tied = candidate[np.abs(np.abs(ip[candidate]) - smallest) <= 1.0]
    index = int(tied[(len(tied) - 1) // 2])
    return dict(
        index=index,
        time_s=float(ip_time[index]),
        ip_A=float(ip[index]),
        tied_samples=int(tied.size),
        tied_times_s=[float(ip_time[k]) for k in tied],
    )


def metrics(prediction, measured):
    prediction = np.asarray(prediction, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    scale = float(prediction @ measured / (prediction @ prediction))
    slope, intercept = np.polyfit(prediction, measured, 1)
    centred_prediction = prediction - prediction.mean()
    centred_measured = measured - measured.mean()
    return dict(
        scale_through_origin=scale,
        scale_centred=float(slope),
        offset_Wb=float(intercept),
        correlation=float(np.corrcoef(prediction, measured)[0, 1]),
        sign_agreement=float(np.mean(np.sign(prediction) == np.sign(measured))),
        sign_agreement_centred=float(
            np.mean(np.sign(centred_prediction) == np.sign(centred_measured))
        ),
        residual_rms_Wb=float(np.sqrt(np.mean((scale * prediction - measured) ** 2))),
        measured_rms_Wb=float(np.sqrt(np.mean(measured**2))),
        spread_prediction_rms_Wb=float(np.sqrt(np.mean(centred_prediction**2))),
        spread_measured_rms_Wb=float(np.sqrt(np.mean(centred_measured**2))),
    )


@lru_cache(maxsize=8)
def dd_flux_definition(dd_version):
    """Return the DD's own sentence defining ``flux_loop/flux``.

    Read from the data dictionary imas-python carries for that version, so
    the sign this referee expects is the dictionary's statement rather than a
    restatement of it.
    """
    root = dd_zip.dd_etree(str(dd_version)).getroot()
    for element in root.iter():
        if (element.get("path_doc") or "") == "flux_loop(i1)/flux":
            return (element.get("documentation") or "").strip()
    raise ValueError(f"DD {dd_version} declares no flux_loop/flux field")


def loop_orientation(points):
    """Z sense of the surface a loop bounds, from the order of its points.

    The signed area of the positions in the ``(R, phi)`` plane gives the sense
    of the surface normal: positive is upward, negative downward.  A single
    position has no order and returns ``None``; the polyline functional returns
    the upward flux at such a point, so callers treat it as upward.
    """
    if len(points) < 3:
        return None
    radius = np.array([point[0] for point in points], dtype=float)
    phi = np.unwrap(np.array([point[2] for point in points], dtype=float))
    area = 0.5 * float(np.sum(radius * np.roll(phi, -1) - np.roll(radius, -1) * phi))
    return 1 if area > 0.0 else -1


def definition_check(copy, loops, total, stored):
    """Compare one copy's stored flux with what its own DD definition expects.

    Up to DD 3.x the normal's Z component points downwards for every loop, so
    the expectation is the negative of the upward-normal flux.  The functional
    returns the flux with the normal following the stored order, which is the
    upward flux on a loop wound one way and the downward flux on a loop wound
    the other, so each loop's winding is restored first: the expectation is the
    downward-normal flux of every stored loop whatever direction a copy's
    points run.  From DD 4.0.0 the normal follows the order of the loop's own
    points, which is the functional's own convention.  A single-point loop has
    no order, so a DD4 copy carrying one has no defined expectation.
    """
    major = str(copy["dd_version"]).split(".", 1)[0]
    counts = [len(item["positions"]) for item in loops["loops"]]
    orientations = [loop_orientation(item["positions"]) for item in loops["loops"]]
    if major == "4":
        defined = np.array([count > 1 for count in counts])
        expected = total
        normal = "point order (right-hand rule over flux_loop/position)"
    else:
        # The functional returns the point-order flux, which is the upward
        # single-point value on an upward-wound loop and the downward one on a
        # downward-wound loop.  Negating the upward-normal flux per loop is the
        # DD 3 downward normal; a single point counts as upward.
        factors = np.array(
            [-1.0 if (item is None or item == 1) else 1.0 for item in orientations]
        )
        defined = np.ones(len(counts), dtype=bool)
        expected = total * factors
        normal = "downward (negative Z); expected = -2*pi*R*A_phi"
    result = dict(
        flux_definition=dd_flux_definition(copy["dd_version"]),
        normal=normal,
        expected_sign=1 if major == "4" else -1,
        defined_loops=int(defined.sum()),
        undetermined_loops=[index for index, ok in enumerate(defined) if not ok],
        normals=dict(
            method=(
                "signed area of flux_loop/position in the (R, phi) plane; a "
                "single-position loop takes the upward psi = 2 pi R A_phi normal"
            ),
            upward=sum(1 for item in orientations if item == 1),
            downward=sum(1 for item in orientations if item == -1),
            unordered=sum(1 for item in orientations if item is None),
            per_loop=[
                "+" if item == 1 else "-" if item == -1 else "?"
                for item in orientations
            ],
        ),
        scale_through_origin=None,
        correlation=None,
        sign_agreement=None,
        compliant=None,
    )
    if defined.any():
        measured = metrics(expected[defined], stored[defined])
        scale = measured["scale_through_origin"]
        result.update(
            scale_through_origin=scale,
            correlation=measured["correlation"],
            sign_agreement=measured["sign_agreement"],
            compliant=bool(scale > 0.0),
        )
    return result


def raw_read_check(path, index, values):
    """Read one stored loop straight from the backend file and compare values.

    The referee opens every copy at the DD version its own IDS declares and
    applies no conversion, so this proves at least one loop per copy reaches
    the receipt's numbers unchanged: the same row read through imas-python and
    through the backend dataset must be bit-identical.
    """
    file = Path(path) / "magnetics.h5"
    with h5py.File(file, "r") as handle:
        dataset = handle["magnetics"]["flux_loop[]&flux&data"]
        raw = np.asarray(dataset[index], dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    count = int(min(raw.size, values.size))
    difference = (
        float(np.abs(raw[:count] - values[:count]).max()) if count else float("nan")
    )
    return dict(
        file=str(file),
        dataset="magnetics/flux_loop[]&flux&data",
        loop_index=index,
        compared=count,
        raw_length=int(raw.size),
        imas_length=int(values.size),
        max_absolute_difference=difference,
        identical=bool(count and difference == 0.0),
    )


def measure(copy, fallback_time=None):
    """Measure one copy and return its record.

    The copy's file hashes are taken before it is opened, so the receipt pins
    the bytes the numbers were measured from rather than whatever the files
    held when the run finished.
    """
    hashes = directory_hashes(copy["path"])
    entry = entry_for(copy["path"], copy["dd_version"])
    try:
        loops = read_loops(entry)
        pf = read_pf(entry)
        chosen = select_slice(loops, pf, fallback_time)
        time = chosen["time_s"]
        stored = np.array(
            [
                float(np.interp(time, loop["time"], loop["flux"]))
                for loop in loops["loops"]
            ]
        )
        for item in pf["skipped"]:
            source = item.pop("current_series", None)
            if source is not None:
                item["current_A"] = float(np.interp(time, source[0], source[1]))
        filament_set = filaments_at(pf, time)
        coil = assemble(
            loops["loops"], psi_at(filament_set, vertex_points(loops["loops"]))
        )
        equilibrium = read_equilibrium(entry, time)
    finally:
        entry.close()

    plasma = plasma_filaments(equilibrium) if equilibrium is not None else None
    plasma_flux = None
    if plasma is not None:
        plasma_flux = assemble(
            loops["loops"], psi_at(plasma, vertex_points(loops["loops"]))
        )

    iron = None
    if copy["iron"]:
        iron = assemble(loops["loops"], iron_flux(vertex_points(loops["loops"])))

    total = coil.copy()
    if plasma_flux is not None:
        total = total + plasma_flux
    if iron is not None:
        total = total + iron

    definition = definition_check(copy, loops, total, stored)
    raw_read = raw_read_check(copy["path"], 0, loops["loops"][0]["flux"])

    record = dict(
        machine=copy["machine"],
        role=copy["role"],
        path=str(copy["path"]),
        provenance=PROVENANCE[(copy["machine"], copy["role"])],
        dd_version=copy["dd_version"],
        cocos_container=dd_equilibrium_convention(copy["dd_version"]),
        cocos_values_documented=copy["values_cocos"],
        cocos_basis=copy["basis"],
        definition=definition,
        raw_read=raw_read,
        hashes=hashes,
        loop_count=len(loops["loops"]),
        loop_type_indices=sorted(
            {
                loop["type_index"]
                for loop in loops["loops"]
                if loop["type_index"] is not None
            }
        ),
        vertex_counts=sorted({len(loop["positions"]) for loop in loops["loops"]}),
        homogeneous_time=loops["homogeneous_time"],
        slice=chosen,
        coil=dict(
            elements=len(pf["elements"]),
            skipped=pf["skipped"],
            total_absolute_mmf_A=filament_set["total_absolute_mmf_A"],
            per_coil_A=filament_set["per_coil_A"],
        ),
        equilibrium=None
        if equilibrium is None
        else dict(
            time_s=equilibrium["time_s"],
            distance_s=equilibrium["distance_s"],
            radius_range_m=[
                float(equilibrium["radius"].min()),
                float(equilibrium["radius"].max()),
            ],
            height_range_m=[
                float(equilibrium["height"].min()),
                float(equilibrium["height"].max()),
            ],
            carries_current_density=equilibrium["density"] is not None,
            current_density_field=None
            if equilibrium["density"] is None
            else equilibrium["density"]["field"],
        ),
        plasma=None
        if plasma is None
        else dict(
            field=plasma["field"],
            total_A=plasma["total_A"],
            nodes=plasma["nodes"],
            nonzero_nodes=plasma["nonzero"],
        ),
        vectors=dict(
            stored=stored.tolist(),
            coil=coil.tolist(),
            plasma=None if plasma_flux is None else plasma_flux.tolist(),
            iron=None if iron is None else iron.tolist(),
            total=total.tolist(),
        ),
        metrics=dict(
            coil=metrics(coil, stored),
            total=metrics(total, stored),
        ),
    )
    scale = record["metrics"]["total"]["scale_through_origin"]
    record["frame"] = dict(
        label=f"{record['machine']}:{record['role']}",
        own_scale=scale,
        own_implied_cocos=17 if scale > 0.0 else 11,
        implied_values_cocos=None,
        basis=None,
        declared_values_cocos=copy["values_cocos"],
        container_cocos=record["cocos_container"],
        values_match_container=None,
        variation_correlation_sign="+"
        if record["metrics"]["total"]["correlation"] > 0.0
        else "-",
    )
    if plasma_flux is not None:
        record["metrics"]["plasma"] = metrics(plasma_flux, stored)
    if iron is not None:
        record["metrics"]["iron"] = metrics(iron, stored)
    return record


def cross_check(records):
    """Compare each machine's copies against each other."""
    rows = {}
    for record in records:
        rows.setdefault(record["machine"], {})[record["role"]] = record
    out = {}
    for machine, copies in rows.items():
        entry = {}
        names = list(copies)
        for left in names:
            for right in names:
                if left >= right:
                    continue
                a = np.array(copies[left]["vectors"]["stored"])
                b = np.array(copies[right]["vectors"]["stored"])
                entry[f"{left}__{right}"] = dict(
                    ratio_of_means=float(np.mean(a) / np.mean(b)),
                    max_absolute_difference=float(np.abs(a - b).max()),
                    max_absolute_sum=float(np.abs(a + b).max()),
                )
        out[machine] = entry
    return out


def relation_sweep(copies, count=7):
    """Check each machine's copy relations across the range they share.

    The measured slice is one sample, so a sign step that varied within a copy
    would not show there.  Every machine holding more than one readable copy is
    re-read, and each pair is compared at ``count`` samples spread over the
    interval every copy covers: a pair that is one sign step apart has a
    vanishing vector sum at every sample, and an identical pair a vanishing
    difference.  The worst value over the sweep is kept.
    """
    groups = {}
    for copy in copies:
        groups.setdefault(copy["machine"], []).append(copy)
    out = {}
    for machine, group in groups.items():
        if len(group) < 2:
            continue
        loops = {}
        low, high = -np.inf, np.inf
        for copy in group:
            entry = entry_for(copy["path"], copy["dd_version"])
            try:
                loops[copy["role"]] = read_loops(entry)["loops"]
            finally:
                entry.close()
            low = max(
                low, max(float(item["time"].min()) for item in loops[copy["role"]])
            )
            high = min(
                high, min(float(item["time"].max()) for item in loops[copy["role"]])
            )
        times = np.linspace(low, high, count)
        rows = {}
        names = list(loops)
        for left in names:
            for right in names:
                if left >= right:
                    continue
                worst_sum = 0.0
                worst_difference = 0.0
                for time in times:
                    a = np.array(
                        [
                            float(np.interp(time, item["time"], item["flux"]))
                            for item in loops[left]
                        ]
                    )
                    b = np.array(
                        [
                            float(np.interp(time, item["time"], item["flux"]))
                            for item in loops[right]
                        ]
                    )
                    if a.size != b.size:
                        worst_sum = worst_difference = float("inf")
                        break
                    worst_sum = max(worst_sum, float(np.abs(a + b).max()))
                    worst_difference = max(worst_difference, float(np.abs(a - b).max()))
                rows[f"{left}__{right}"] = dict(
                    times_s=[float(time) for time in times],
                    max_absolute_sum=worst_sum,
                    max_absolute_difference=worst_difference,
                )
        out[machine] = dict(shared_range_s=[float(low), float(high)], pairs=rows)
    return out


def resolve_frames(records):
    """Place every copy's values in a COCOS frame without presuming any right.

    Each copy is first judged against its own Data Dictionary definition: for
    DD 3.x the stored flux must be the negative of the upward-normal flux, and
    for DD 4.x it must follow the loop's point order.  A copy that satisfies its
    own definition carries its container's frame; one whose values are the
    exact opposite carries the neighbouring frame; and a single-point DD 4 copy
    has no defined expectation, so its frame stays open until an exact copy
    relation fills it.  Two copies whose vectors sum to zero differ by a sign
    flip, and two whose vectors are identical carry the same frame.

    A DD 3 copy whose loops wind both ways is the third open case: its
    expectation is per loop, so a single per-loop score is not evidence about
    one global sign, and its frame is likewise taken from the exact relations.
    """
    by_label = {record["frame"]["label"]: record for record in records}
    for record in records:
        frame = record["frame"]
        definition = record["definition"]
        scale = definition["scale_through_origin"]
        normals = definition["normals"]
        mixed_winding = normals["upward"] > 0 and normals["downward"] > 0
        if definition["compliant"] is None:
            frame["implied_values_cocos"] = None
            frame["basis"] = (
                "single-point loop under a point-order definition: no expected "
                "sign, so the definition leaves the frame open"
            )
        elif mixed_winding and str(record["dd_version"]).split(".", 1)[0] != "4":
            # The DD 3 expectation is per loop, so a copy whose loops wind both
            # ways cannot turn it into one global sign; a failed per-loop score
            # is then not evidence of a one-step frame shift.
            frame["implied_values_cocos"] = None
            frame["basis"] = (
                "DD 3 fixes one normal while this copy's loops wind both ways "
                "("
                f"{normals['upward']} upward, {normals['downward']} downward): "
                "the per-loop definition score is not evidence for one sign, so "
                "the frame is read from the exact copy relation"
            )
        elif definition["compliant"]:
            frame["implied_values_cocos"] = frame["container_cocos"]
            frame["basis"] = (
                f"own DD definition: stored flux agrees with the closed-form "
                f"expectation at scale {scale:+.3f} over "
                f"{definition['defined_loops']} loops, so the values carry the "
                f"container's COCOS {frame['container_cocos']}"
            )
        else:
            frame["implied_values_cocos"] = 17 if frame["container_cocos"] == 11 else 11
            frame["basis"] = (
                f"own DD definition: stored flux is the exact opposite of the "
                f"closed-form expectation at scale {scale:+.3f} over "
                f"{definition['defined_loops']} loops, so the values carry the "
                f"frame one COCOS step from the container's "
                f"{frame['container_cocos']}"
            )

    relations = []
    for machine, pairs in cross_check(records).items():
        for name, values in pairs.items():
            left, right = name.split("__")
            left_label = f"{machine}:{left}"
            right_label = f"{machine}:{right}"
            magnitude = max(
                1.0,
                abs(
                    float(np.mean(np.array(by_label[left_label]["vectors"]["stored"])))
                ),
            )
            if values["max_absolute_sum"] <= 1e-9 * magnitude:
                relations.append((left_label, right_label, True))
            elif values["max_absolute_difference"] <= 1e-9 * magnitude:
                relations.append((left_label, right_label, False))

    def propagate(machine_prefix):
        changed = True
        while changed:
            changed = False
            for left, right, flip in relations:
                if not left.startswith(machine_prefix):
                    continue
                for source, target in ((left, right), (right, left)):
                    source_frame = by_label[source]["frame"]["implied_values_cocos"]
                    if source_frame is None:
                        continue
                    if by_label[target]["frame"]["implied_values_cocos"] is not None:
                        continue
                    by_label[target]["frame"]["implied_values_cocos"] = (
                        17 if (source_frame == 17) != flip else 11
                    )
                    by_label[target]["frame"]["basis"] = (
                        f"{'exact negative of' if flip else 'identical to'} {source}"
                    )
                    changed = True

    for machine in dict.fromkeys(record["machine"] for record in records):
        propagate(f"{machine}:")

    for record in records:
        frame = record["frame"]
        if frame["implied_values_cocos"] is None:
            frame["values_match_container"] = None
            continue
        frame["values_match_container"] = (
            frame["implied_values_cocos"] == frame["container_cocos"]
        )


def main():
    records = []
    machine_time = {}
    # A machine's curated copy is measured first so a source copy without an
    # Ip signal inherits that machine's slice time.
    ordered = sorted(
        COPIES, key=lambda item: (item["machine"], item["role"] != "curated")
    )
    for copy in ordered:
        fallback = machine_time.get(copy["machine"])
        record = measure(copy, fallback_time=fallback)
        records.append(record)
        if record["slice"]["ip_A"] is not None:
            machine_time.setdefault(copy["machine"], record["slice"]["time_s"])
    resolve_frames(records)
    receipt = dict(
        method=(
            "nova coil field (air core, 6x6 filaments per coil section over 5/6 of "
            "the declared rectangle, current x signed turns) plus the copy's own "
            "plasma current density where it carries one, evaluated as a "
            "closed-polyline angle-weighted flux; WEST adds the landed 40 mm iron "
            "solution separately"
        ),
        slice_rule=(
            "smallest |Ip| sample whose coils carry current, taking the lower "
            "median of a tied run; a copy without Ip uses its machine's curated "
            "slice time"
        ),
        copies=records,
        cross_check=cross_check(records),
        relation_sweep=relation_sweep(COPIES),
    )
    destination = Path("scripts/flux_loop_sign_referee/receipt.json")
    destination.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(destination)
    for record in records:
        m = record["metrics"]["total"]
        print(
            f"{record['machine']:5s} {record['role']:8s} dd={record['dd_version']:6s} "
            f"cocos={record['cocos_container']:2d}"
            f"/{record['cocos_values_documented']:2d} "
            f"t={record['slice']['time_s']:.6f} n={record['loop_count']:3d} "
            f"scale={m['scale_through_origin']:+.5f} centred={m['scale_centred']:+.5f} "
            f"r={m['correlation']:+.6f} "
            f"definition={record['definition']['scale_through_origin']} "
            f"raw_identical={record['raw_read']['identical']} "
            f"frame={record['frame']['implied_values_cocos']}"
            f" ({record['frame']['basis']})"
        )


if __name__ == "__main__":
    main()
