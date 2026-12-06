"""Independent per-flux-loop coil, iron and plasma flux for WEST 57410.

The WEST 57410 magnetics set carries 17 flux loops.  This module reports, for
each loop, the coil flux from the measured ``pf_active`` currents, the iron flux
from nova's solved iron magnetisation, and the measured flux, at two slices:

``vacuum``
    32.000663 s, the pre-magnetisation sample with zero plasma current.  The
    iron solutions are the landed uniform 40 mm and 80 mm meshes, solved by the
    measurement-validation run and reused here from their ``solution.pkl``
    states; the coil currents are the curated slice's own.
``flat_top``
    38.172066 s, the flat-top slice of imas-efit's reconstructed state.  The
    plasma term integrates imas-efit's toroidal current density with nova's
    Green's functions, and the iron is solved on the 80 mm mesh driven by the
    coils *and* the plasma.

Flux convention, stated once.  nova returns the total poloidal flux threading a
loop, ``psi = 2 pi R A_phi`` [Wb] per ampere of source current, from
:func:`nova.biot.greens.greens_psi`; that is the full 2 pi flux, not the
per-radian stream function.  The curated copy is Data Dictionary 4.1.0
(COCOS 17), and ``magnetics/flux_loop/flux`` is read at its stored sign.  The
same loops read at DD 3.42.0 (COCOS 11) are -1 times these values, so a sign
comparison against another model's numbers must state its own convention.

Provenance is carried on every term: the pulse copy and its ``magnetics`` and
``pf_active`` digests, the imas-efit state and its ``equilibrium.h5`` digest, and
each reused iron solution with its digest.

Run on a compute partition; the flat-top iron solve is the heavy step::

    python -m scripts.west_measurement_validation.flux_loops --output <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402
import numpy as np  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from scripts.west_measurement_validation import inputs  # noqa: E402
from scripts.west_measurement_validation import measure  # noqa: E402

VACUUM_TIME = 32.000663
FLAT_TOP_TIME = 38.172066

STATE = Path(
    "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
    "r-20261205T181206275338-w57c-s1/solver/sliceA/state"
)
STATE_FILE = STATE / "equilibrium.h5"
STATE_SHA256 = "c5c2eed7a9dbec6fc9f91314e428b4204a06ec5899ab02a9dca746ce7597c536"
DATA_SHA256 = {
    "magnetics": "f65107c2be6d7029d8f7553b95e4d0a56a47a4e21d9bbf5efc0ca9284b5b2dd7",
    "pf_active": "c22d3870163f6211995e437b551ed21ac0ef549d1c43c988802b941b3b25a3f0",
}

# The landed vacuum iron solutions, by mesh.  Mesh order is primary first.
IRON_SOLUTIONS = {
    "uniform-0.04": Path(
        "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
        "r-20261114T144536248146-icm-measurement-validation/"
        "evidence/uniform-0.04/solution.pkl"
    ),
    "uniform-0.08": Path(
        "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
        "r-20261114T144536248146-icm-measurement-validation/"
        "evidence/true-80mm/solution.pkl"
    ),
}
PRIMARY_VACUUM_MESH = "uniform-0.04"

# imas-efit's reference numbers, quoted from wflm-s1 (not yet landed) as handed
# over for cross-reference; neither model is judged by agreement with the other.
IMAS_EFIT_REFERENCE = {
    "source": "imas-efit wflm-s1 (not yet landed), fixed solver",
    "convention": "imas-efit's own; signs quoted as reported, not reconciled here",
    "vacuum_coil_Wb": [2.2, 2.6],
    "vacuum_iron_Wb": [-4.3, -2.8],
    "vacuum_plasma_Wb": 0.0,
    "vacuum_offset_measured_minus_predicted_Wb": 9.03,
    "vacuum_gauge_free_spread_Wb": 0.20,
}

CHUNK = 2048


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, record):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_digest(path, expected, label):
    found = digest(path)
    if not found.startswith(expected):
        raise ValueError(f"the {label} digest {found} does not begin {expected}")
    return found


def loop_geometry(diagnostics):
    return np.array([[loop["radius"], loop["height"]] for loop in diagnostics["loops"]])


def read_measured(diagnostics, time):
    """Return the measured flux vector and the read actually used.

    The curated ``magnetics`` samples sit on integer-second triplets, so the
    flat-top time 38.172066 s falls between the 38.0036 s and 38.9989 s samples.
    Each loop signal is linearly interpolated, and the bracketing values are
    returned so the interpolation's own size is on the record.
    """
    entry = inputs._entry()
    try:
        magnetics = entry.get("magnetics")
        times = np.asarray(magnetics.time)
        flux = np.array([np.asarray(loop.flux.data) for loop in magnetics.flux_loop])
    finally:
        entry.close()
    nearest = int(np.argmin(np.abs(times - time)))
    exact = abs(times[nearest] - time) < 1e-6
    values = np.array([np.interp(time, times, row) for row in flux])
    upper = int(np.searchsorted(times, time))
    upper = min(max(upper, 1), len(times) - 1)
    lower = upper - 1
    left = np.array([flux[k][lower] for k in range(len(flux))])
    right = np.array([flux[k][upper] for k in range(len(flux))])
    return dict(
        time_s=float(time),
        nearest_sample_s=float(times[nearest]),
        nearest_distance_s=float(abs(times[nearest] - time)),
        exact_sample=bool(exact),
        bracketing_samples_s=[float(times[lower]), float(times[upper])],
        values=values.tolist(),
        interpolation_bracket_delta_Wb=(right - left).tolist(),
        interpolation_bracket_delta_max_Wb=float(np.abs(right - left).max()),
    )


def evaluate_chunked(points, radius, height, amps):
    """Return (B_R, B_Z) at (N, 2) points from a filament set, in chunks."""
    points = np.asarray(points, dtype=np.float64)
    total = np.empty_like(points)
    for start in range(0, len(points), CHUNK):
        stop = min(start + CHUNK, len(points))
        total[start:stop] = inputs.evaluate(
            points[start:stop], (radius, height, amps, None)
        )
    return total


def flux_chunked(points, radius, height, amps):
    points = np.asarray(points, dtype=np.float64)
    total = np.empty(len(points))
    for start in range(0, len(points), CHUNK):
        stop = min(start + CHUNK, len(points))
        total[start:stop] = inputs.flux(
            points[start:stop], (radius, height, amps, None)
        )
    return total


def coil_flux(loops, time):
    filaments = inputs.filaments(time)
    return flux_chunked(loops, filaments[0], filaments[1], filaments[2]), filaments


def iron_flux_from_solution(loops, path):
    with Path(path).open("rb") as stream:
        solution = pickle.load(stream)
    psi = solution.bound_currents().psi(loops, order=24)
    return np.asarray(psi), solution


def iron_flux_from_solution_path(loops, path, row):
    psi, solution = iron_flux_from_solution(loops, path)
    row.update(
        cells=int(solution.cell_count),
        unknowns=int(np.asarray(solution.linear_coefficients).size),
        converged=bool(solution.converged),
        termination=solution.termination,
        iterations=int(solution.iterations),
    )
    return psi


def plasma_source():
    """Return imas-efit's flat-top toroidal current density as source filaments.

    ``profiles_2d[0].j_phi`` is the Data Dictionary 4.1 toroidal current density
    [A/m^2] on a rectangular grid whose nodes are ``grid.dim1`` (R) and
    ``grid.dim2`` (Z).  A node-integrated ``sum(j_phi * dR * dZ)`` reproduces the
    reconstructed plasma current to better than 1 A, which pins that reading.
    """
    import imas

    entry = imas.DBEntry(f"imas:hdf5?path={STATE}", "r")
    try:
        equilibrium = entry.get("equilibrium")
        times = np.asarray(equilibrium.time)
        index = int(np.argmin(np.abs(times - FLAT_TOP_TIME)))
        if abs(times[index] - FLAT_TOP_TIME) > 1e-3:
            raise ValueError(
                f"the state has no time_slice within 1 ms of {FLAT_TOP_TIME}"
            )
        profile = equilibrium.time_slice[index].profiles_2d[0]
        j_phi = np.asarray(profile.j_phi)
        radius = np.asarray(profile.grid.dim1)
        height = np.asarray(profile.grid.dim2)
        r_grid, z_grid = np.meshgrid(radius, height, indexing="ij")
        d_radius = np.gradient(radius)
        d_height = np.gradient(height)
        area = np.abs(np.outer(d_radius, d_height))
        current = j_phi * area
        mask = j_phi != 0.0
        source = (
            r_grid[mask],
            z_grid[mask],
            current[mask],
        )
        total_current = float(current.sum())
    finally:
        entry.close()
    return dict(
        time_s=float(times[index]),
        index=index,
        nodes=int(j_phi.size),
        nonzero_nodes=int(mask.sum()),
        current_A=total_current,
        radius_range_m=[float(radius.min()), float(radius.max())],
        height_range_m=[float(height.min()), float(height.max())],
        source_radius=source[0],
        source_height=source[1],
        source_amps=source[2],
    )


def solve_flat_top_iron(loops, coil_filaments, plasma):
    """Solve the 80 mm iron driven by the coils and the plasma together."""
    outline, machine_row = measure.iron_outline()
    region, b_field, permeability, limb = measure.iron_problem(outline)
    label = "uniform-0.08"
    path = measure.OPERATOR[label]
    if not path.is_file():
        raise FileNotFoundError(f"the persisted operator {path} is missing")
    interaction = iron.load_magnetisation_interaction(
        path,
        region=region,
        cell_size=measure.MACHINES[label]["cell_size"],
        basis="linear",
    )

    coil_radius, coil_height, coil_amps = coil_filaments[:3]

    def external_field(points):
        points = np.asarray(points, dtype=np.float64)
        field = evaluate_chunked(points, coil_radius, coil_height, coil_amps)
        field = field + evaluate_chunked(
            points,
            plasma["source_radius"],
            plasma["source_height"],
            plasma["source_amps"],
        )
        return field

    solution = iron.solve_magnetisation(
        region,
        external_field,
        b_field,
        permeability,
        cell_size=measure.MACHINES[label]["cell_size"],
        basis="linear",
        tolerance=1e-8,
        max_iterations=20,
        fill_fraction=outline.fill,
        cross_field_factor=outline.cross_field,
        interaction=interaction,
    )
    psi = solution.bound_currents().psi(loops, order=24)
    row = dict(
        mesh=label,
        operator=str(path),
        operator_bytes=int(path.stat().st_size),
        operator_digest=digest(path),
        operator_excess_over_bound=measure.MACHINES[label]["excess"],
        cells=int(solution.cell_count),
        unknowns=int(np.asarray(solution.linear_coefficients).size),
        converged=bool(solution.converged),
        termination=solution.termination,
        iterations=int(solution.iterations),
        residual_history=[float(value) for value in solution.residual_history],
        mu_range=[
            float(np.min(solution.permeability_relative)),
            float(np.max(solution.permeability_relative)),
        ],
        machine=str(machine_row["target"]),
        machine_dd_version=machine_row["dd_version"],
        limb_width_m=float(outline.limb_width),
        limb_depth_m=float(outline.limb_depth),
    )
    return np.asarray(psi), row, solution


def table(diagnostics, measured, coil, iron_by_mesh, plasma, primary_mesh):
    loops = diagnostics["loops"]
    measured_array = np.asarray(measured["values"])
    coil_array = np.asarray(coil)
    iron_primary = np.asarray(iron_by_mesh[primary_mesh])
    predicted = coil_array + iron_primary
    if plasma is not None:
        predicted = predicted + np.asarray(plasma)
    rows = []
    for k, loop in enumerate(loops):
        row = dict(
            index=k,
            name=loop["name"],
            radius_m=float(loop["radius"]),
            height_m=float(loop["height"]),
            measured_Wb=float(measured_array[k]),
            coil_Wb=float(coil_array[k]),
            iron_Wb=float(iron_primary[k]),
            predicted_Wb=float(predicted[k]),
        )
        if plasma is not None:
            row["plasma_Wb"] = float(np.asarray(plasma)[k])
        rows.append(row)
    offset = float(measured_array.mean() - predicted.mean())
    spread_measured = measured_array - measured_array.mean()
    spread_predicted = predicted - predicted.mean()
    spread_residual = spread_measured - spread_predicted
    return dict(
        time_s=measured["time_s"],
        measured_read={
            key: value for key, value in measured.items() if key != "values"
        },
        primary_iron_mesh=primary_mesh,
        loops=rows,
        means_Wb=dict(
            measured=float(measured_array.mean()),
            coil=float(coil_array.mean()),
            iron=float(iron_primary.mean()),
            plasma=None if plasma is None else float(np.asarray(plasma).mean()),
            predicted=float(predicted.mean()),
        ),
        offset_measured_minus_predicted_Wb=offset,
        gauge_free=dict(
            measured=spread_measured.tolist(),
            predicted=spread_predicted.tolist(),
            residual=spread_residual.tolist(),
            residual_rms_Wb=float(np.sqrt(np.mean(spread_residual**2))),
            residual_max_Wb=float(np.abs(spread_residual).max()),
        ),
        iron_other_meshes_Wb={
            mesh: np.asarray(values).tolist()
            for mesh, values in iron_by_mesh.items()
            if mesh != primary_mesh
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--slice",
        choices=("vacuum", "flat-top", "both"),
        default="both",
    )
    parser.add_argument("--reuse-iron", type=Path, default=None)
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("the flat-top iron solve requires float64")
    args.output.mkdir(parents=True, exist_ok=True)

    record = dict(
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        module=str(Path(__file__).resolve()),
        cwd=str(Path.cwd().resolve()),
        command=" ".join([sys.executable, *sys.argv]),
        device=jax.devices()[0].device_kind,
        flux_convention=(
            "psi = 2 pi R A_phi, total poloidal flux threading the loop [Wb], "
            "full 2 pi (not per radian); the curated copy is DD 4.1.0 (COCOS 17) "
            "and flux_loop/flux is read at its stored sign"
        ),
        data_sha256={
            key: check_digest(inputs.DATA / f"{key}.h5", expected, f"{key}.h5")
            for key, expected in DATA_SHA256.items()
        },
        state_sha256=check_digest(STATE_FILE, STATE_SHA256, "state equilibrium.h5"),
        iron_solution_sha256={
            mesh: digest(path) for mesh, path in IRON_SOLUTIONS.items()
        },
        imas_efit_reference=IMAS_EFIT_REFERENCE,
        phase="reading",
    )
    save(args.output / "receipt.json", record)
    print("PROVENANCE " + json.dumps(record), flush=True)

    diagnostics = inputs.diagnostics()
    loops = loop_geometry(diagnostics)
    record["diagnostics"] = dict(
        time_s=diagnostics["time_s"],
        plasma_current_A=diagnostics["ip_A"],
        flux_loops=len(diagnostics["loops"]),
        loop_names=[loop["name"] for loop in diagnostics["loops"]],
    )
    save(args.output / "receipt.json", record)

    slices = {}
    if args.slice in ("vacuum", "flat-top", "both"):
        measured = read_measured(diagnostics, VACUUM_TIME)
        coil, filaments = coil_flux(loops, VACUUM_TIME)
        iron_by_mesh = {}
        iron_rows = {}
        for mesh, path in IRON_SOLUTIONS.items():
            row = dict(path=str(path), sha256=digest(path))
            iron_by_mesh[mesh] = iron_flux_from_solution_path(loops, path, row)
            iron_rows[mesh] = row
        slices["vacuum"] = table(
            diagnostics, measured, coil, iron_by_mesh, None, PRIMARY_VACUUM_MESH
        )
        slices["vacuum"]["iron_solutions"] = iron_rows
        record["slices"] = slices
        save(args.output / "receipt.json", record)
        print("VACUUM " + json.dumps(slices["vacuum"]["means_Wb"]), flush=True)

    if args.slice in ("flat-top", "both"):
        measured = read_measured(diagnostics, FLAT_TOP_TIME)
        coil, filaments = coil_flux(loops, FLAT_TOP_TIME)
        plasma = plasma_source()
        plasma_psi = flux_chunked(
            loops,
            plasma["source_radius"],
            plasma["source_height"],
            plasma["source_amps"],
        )
        plasma_row = {
            key: value for key, value in plasma.items() if not key.startswith("source_")
        }
        plasma_row["flux_Wb"] = plasma_psi.tolist()
        if args.reuse_iron is not None and args.reuse_iron.is_file():
            with args.reuse_iron.open("rb") as stream:
                solution = pickle.load(stream)
            iron_psi = np.asarray(solution.bound_currents().psi(loops, order=24))
            iron_row = dict(path=str(args.reuse_iron), reused=True)
        else:
            iron_psi, iron_row, solution = solve_flat_top_iron(loops, filaments, plasma)
            with (args.output / "solution.pkl").open("wb") as stream:
                pickle.dump(solution, stream)
        slices["flat_top"] = table(
            diagnostics,
            measured,
            coil,
            {"uniform-0.08": iron_psi},
            plasma_psi,
            "uniform-0.08",
        )
        slices["flat_top"]["plasma_source"] = plasma_row
        slices["flat_top"]["iron_solution"] = iron_row
        slices["flat_top"]["state_note"] = (
            "the imas-efit state c5c2eed7a9dbec6f predates the iron double-count "
            "fix; that fix changed only no-plasma slices, so this plasma slice "
            "is valid as read (imas-efit, 2026-12-06)"
        )
        record["slices"] = slices
        save(args.output / "receipt.json", record)
        print("FLATTOP " + json.dumps(slices["flat_top"]["means_Wb"]), flush=True)

    record["phase"] = "complete"
    save(args.output / "receipt.json", record)
    print("SUMMARY " + json.dumps(record["slices"]), flush=True)


if __name__ == "__main__":
    main()
