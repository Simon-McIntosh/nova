"""Audit the inputs the WEST 57410 measurement score is computed from.

The score compares a modelled vacuum field with the pulse's poloidal field probes
and flux loops.  A misfit charged to a source term -- a coil, a circuit, the
plasma, the iron or its permeability table -- has to survive a check of the
inputs those terms are built from.  This driver runs that check.  It reads, and
writes nothing but the audit record.

``coils``
    whether the synthesised circuits reach the field at all, and whether every
    coil's turn count, current and magnetomotive force agree with the upstream
    archive.
``magnetics``
    whether the probes and the flux loops carry a consistent poloidal-flux sign
    relative to the modelled field, against the upstream archive.
``strength``
    what a free gain, a free gain per coil, and a free gain per radial band can
    and cannot absorb, so a "the source is N times too strong" claim can be told
    from a model whose shape does not match.
``iron``
    which iron descriptions exist and whether any of them is independent, with
    each region's poloidal section.
``material``
    the permeability table's rows, its linear region, and whether the implied H
    increases with B.

Run it with the repository environment, from a checkout or a worktree::

    python -m scripts.west_measurement_validation.input_audit --output <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402
import imas  # noqa: E402
import shapely  # noqa: E402

assert jax.config.jax_enable_x64

from nova.biot.greens import greens_bz_br  # noqa: E402

from scripts.west_measurement_validation import (  # noqa: E402
    contracts,
    field_attribution,
    inputs,
    measure,
)

# The upstream archive of the same pulse at the DD version it was written in, and
# imas-efit's own copy of it: two descriptions produced without reference to the
# curated 4.1.0 slice.
UPSTREAM = Path("/home/ITER/tauleil/Public/imasdb/WEST/57410/0")
UPSTREAM_DD = "3.42.0"
WEST_DATA = Path("/home/ITER/mcintos/Code/imas-efit/tests/data/imas/WEST")
MACHINE = WEST_DATA / "machine" / "dd4-1-0"

# Every iron_core the workspace holds, including the ones quoted as the
# provenance of the 57410 outline.
IRON_DESCRIPTIONS = (
    ("57410 curated", WEST_DATA / "57410", "4.1.0"),
    ("57410 source copy", WEST_DATA / "57410-v3-42-0", "3.42.0"),
    ("63159 curated", WEST_DATA / "63159", "4.1.0"),
    ("63159 source copy", WEST_DATA / "63159-v3-42-0", "3.42.0"),
    ("62751 curated", WEST_DATA / "62751", "4.1.0"),
    ("62751 source copy", WEST_DATA / "62751-v3-42-0", "3.42.0"),
)

MU0 = 4e-7 * np.pi


def open_db(path, dd_version):
    return imas.DBEntry(f"imas:hdf5?path={path}", "r", dd_version=dd_version)


def optional(node, name, default):
    """Return ``node.name``, or ``default`` for an unwritten IDS node."""
    try:
        return getattr(node, name)
    except AttributeError:
        return default


def coil_inputs(path, dd_version, time):
    """Return per-coil turns, currents and circuit wiring from one database."""
    entry = open_db(path, dd_version)
    try:
        active = entry.get("pf_active")
        times = np.asarray(active.time)
        index = int(np.argmin(np.abs(times - time)))
        rows = {}
        for coil in active.coil:
            element = coil.element[0]
            rows[str(coil.name)] = dict(
                turns=float(element.turns_with_sign),
                elements=len(coil.element),
                current=float(np.interp(time, times, np.asarray(coil.current.data))),
                circuits=[int(value) for value in optional(coil, "circuit", [])],
            )
        wiring = {}
        for coil in active.coil:
            for link in optional(coil, "circuit", []):
                key = int(getattr(link, "circuit", 0))
                wiring.setdefault(key, []).append(str(coil.name))
        supply = list(optional(active, "supply", []))
        supply_currents = [
            float(np.asarray(item.current.data)[index])
            for item in supply
            if len(item.current.data)
        ]
        return dict(
            rows=rows,
            wiring=wiring,
            supply_count=len(supply),
            supply_currents=supply_currents,
        )
    finally:
        entry.close()


def magnetics(path, dd_version, time):
    """Return probe fields, flux-loop fluxes and plasma current at one time."""
    entry = open_db(path, dd_version)
    try:
        mag = entry.get("magnetics")
        times = np.asarray(mag.time)
        index = int(np.argmin(np.abs(times - time)))
        probes = []
        probe_names = []
        for probe in mag.b_field_pol_probe:
            probes.append(float(np.asarray(probe.field.data)[index]))
            probe_names.append(str(probe.name))
        loops = []
        loop_names = []
        for loop in mag.flux_loop:
            loops.append(float(np.asarray(loop.flux.data)[index]))
            loop_names.append(str(loop.name))
        ip = float(np.asarray(mag.ip[0].data)[index])
        return dict(
            probes=probes,
            probe_names=probe_names,
            loops=loops,
            loop_names=loop_names,
            ip_A=ip,
            time_s=float(times[index]),
        )
    finally:
        entry.close()


def passive_loops(path, dd_version, time):
    """Return the pf_passive loop currents and the position each one declares.

    A passive structure carrying a net current is a field source the air arm
    does not model, so its size has to be measured rather than assumed absent.
    The fabricated geometry is reported as written: a single outline vertex is a
    point, not a plate.
    """
    entry = open_db(path, dd_version)
    try:
        passive = entry.get("pf_passive")
        times = np.asarray(passive.time)
        index = int(np.argmin(np.abs(times - time)))
        rows = []
        for loop in passive.loop:
            element = loop.element[0]
            outline = element.geometry.outline
            rows.append(
                dict(
                    name=str(loop.name),
                    radius=[float(value) for value in np.atleast_1d(outline.r)],
                    height=[float(value) for value in np.atleast_1d(outline.z)],
                    turns=float(element.turns_with_sign),
                    current_A=float(np.asarray(loop.current.data)[index]),
                    geometry_type=int(element.geometry.geometry_type),
                )
            )
        return dict(loop_count=len(rows), loops=rows, time_s=float(times[index]))
    finally:
        entry.close()


def coil_extents(path, dd_version):
    """Return each pf_active coil's declared rectangle centre and extent."""
    entry = open_db(path, dd_version)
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


def iron_core(path, dd_version):
    """Return the iron_core outlines and material of one database."""
    entry = open_db(path, dd_version)
    try:
        core = entry.get("iron_core")
        segments = []
        for segment in core.segment:
            outline = segment.geometry.outline
            radius = [float(value) for value in outline.r]
            height = [float(value) for value in outline.z]
            polygon = shapely.Polygon(np.column_stack((radius, height)))
            segments.append(
                dict(
                    radius=radius,
                    height=height,
                    area_m2=float(polygon.area) if polygon.is_valid else 0.0,
                    b_field=[float(value) for value in segment.b_field],
                    permeability_relative=[
                        float(value) for value in segment.permeability_relative
                    ],
                )
            )
        return segments
    finally:
        entry.close()


def fit(prediction, measured):
    """Return one column's shared offset-and-gain fit, scored by ``measure``."""
    offset, gain = measure.affine(prediction, measured)
    mapped = measure.mapped(prediction, (offset, gain))
    return dict(
        offset=offset,
        gains=[gain],
        rms=measure.residual(mapped, measured)["rms"],
    )


def offset_only(measured):
    """Return the single-offset reading of ``measured``, scored by ``measure``."""
    return dict(
        offset=float(np.mean(measured)),
        gains=[],
        rms=measure.residual(np.full_like(measured, np.mean(measured)), measured)[
            "rms"
        ],
    )


def joint_fit(columns, target):
    """Return a shared offset and one gain per column, scored by ``measure``."""
    design = np.column_stack([np.ones(target.size), *columns])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    return dict(
        offset=float(coefficients[0]),
        gains=[float(value) for value in coefficients[1:]],
        rms=measure.residual(design @ coefficients, target)["rms"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)

    diagnostics = inputs.diagnostics()
    time = inputs.TIME
    filaments = inputs.filaments()
    points = measure.probe_points(diagnostics)
    loops = np.array(
        [[loop["radius"], loop["height"]] for loop in diagnostics["loops"]]
    )
    sel = [probe for probe in diagnostics["probes"] if not probe["toroidal"]]
    names = [probe["name"] for probe in sel]
    angles = np.array([probe["angle"] for probe in sel])
    measured_probe = np.array([probe["measured"] for probe in sel])
    measured_loop = np.array([loop["measured"] for loop in diagnostics["loops"]])
    air_probe = measure.project(
        inputs.evaluate(points, filaments), measure.probe_angles(diagnostics)
    )
    air_loop = inputs.flux(loops, filaments)

    record = dict(
        pulse=inputs.PULSE,
        time_s=time,
        dd_version=inputs.DD_VERSION,
        dataset=str(inputs.DATA),
        upstream=str(UPSTREAM),
        upstream_dd_version=UPSTREAM_DD,
    )

    # -- coils ---------------------------------------------------------------
    curated = coil_inputs(inputs.DATA, inputs.DD_VERSION, time)
    upstream = coil_inputs(UPSTREAM, UPSTREAM_DD, time)
    census = inputs.coil_census()
    census_turns = {coil["name"]: float(coil["nturn"]) for coil in census}
    coil_rows = []
    for name in curated["rows"]:
        row = curated["rows"][name]
        other = upstream["rows"].get(name)
        coil_rows.append(
            dict(
                name=name,
                turns_dd=row["turns"],
                turns_census=census_turns.get(name),
                current_A=row["current"],
                current_upstream_A=None if other is None else other["current"],
                current_difference_A=None
                if other is None
                else row["current"] - other["current"],
                mmf_A_turn=row["current"] * row["turns"],
                circuit_links=row["circuits"],
            )
        )
    record["coil_summary"] = dict(
        coil_count=len(coil_rows),
        curated_circuit_links=sum(
            len(row["circuits"]) for row in curated["rows"].values()
        ),
        curated_supply_count=curated["supply_count"],
        curated_circuit_groups=len(curated["wiring"]),
        curated_wiring=curated["wiring"],
        upstream_circuit_links=sum(
            len(row["circuits"]) for row in upstream["rows"].values()
        ),
        upstream_supply_count=upstream["supply_count"],
        upstream_circuit_groups=len(upstream["wiring"]),
        turns_mismatch_with_census=[
            row["name"] for row in coil_rows if row["turns_dd"] != row["turns_census"]
        ],
        max_current_difference_A=float(
            max(abs(row["current_difference_A"]) for row in coil_rows)
        ),
        plasma_current_A=diagnostics["ip_A"],
    )
    record["coils"] = coil_rows

    # -- the coil geometry the field is actually built from ------------------
    declared = coil_extents(inputs.DATA, inputs.DD_VERSION)
    machine_declared = coil_extents(MACHINE, inputs.DD_VERSION)
    per_coil = filaments[0].size // len(census)
    geometry_rows = []
    for k, coil in enumerate(census):
        span = slice(k * per_coil, (k + 1) * per_coil)
        width = float(filaments[0][span].max() - filaments[0][span].min())
        depth = float(filaments[1][span].max() - filaments[1][span].min())
        row = declared[coil["name"]]
        geometry_rows.append(
            dict(
                name=coil["name"],
                declared_width_m=row["width"],
                declared_depth_m=row["depth"],
                census_width_m=width,
                census_depth_m=depth,
                width_ratio=row["width"] / width if width else None,
                depth_ratio=row["depth"] / depth if depth else None,
                machine_width_m=machine_declared[coil["name"]]["width"],
                machine_depth_m=machine_declared[coil["name"]]["depth"],
            )
        )
    record["coil_geometry"] = dict(
        rows=geometry_rows,
        width_ratio_min=float(min(row["width_ratio"] for row in geometry_rows)),
        width_ratio_max=float(max(row["width_ratio"] for row in geometry_rows)),
        depth_ratio_min=float(min(row["depth_ratio"] for row in geometry_rows)),
        depth_ratio_max=float(max(row["depth_ratio"] for row in geometry_rows)),
        machine_equals_pulse=bool(
            all(
                row["machine_width_m"] == row["declared_width_m"]
                and row["machine_depth_m"] == row["declared_depth_m"]
                for row in geometry_rows
            )
        ),
    )

    # -- passive structures carrying net current ----------------------------
    passive = passive_loops(inputs.DATA, inputs.DD_VERSION, time)
    passive_upstream = passive_loops(UPSTREAM, UPSTREAM_DD, time)
    passive_radius = np.array([loop["radius"][0] for loop in passive["loops"]])
    passive_height = np.array([loop["height"][0] for loop in passive["loops"]])
    passive_current = np.array(
        [loop["turns"] * loop["current_A"] for loop in passive["loops"]]
    )
    bz_passive, br_passive = greens_bz_br(
        points[:, 0, None], points[:, 1, None], passive_radius, passive_height
    )
    passive_components = np.column_stack(
        (br_passive @ passive_current, bz_passive @ passive_current)
    )
    passive_field = measure.project(passive_components, angles)
    with_passive = air_probe + passive_field
    residual = air_probe - measured_probe
    projection = np.dot(passive_field, residual) / np.dot(passive_field, passive_field)
    explained = 1.0 - np.sum((residual - projection * passive_field) ** 2) / np.sum(
        residual**2
    )
    joint = joint_fit([air_probe, passive_field], measured_probe)
    record["passive"] = dict(
        loop_count=passive["loop_count"],
        loops=passive["loops"],
        upstream_currents_A=[loop["current_A"] for loop in passive_upstream["loops"]],
        field_rms_T=float(np.sqrt(np.mean(passive_field**2))),
        field_over_model_rms=float(
            np.sqrt(np.mean(passive_field**2)) / np.sqrt(np.mean(air_probe**2))
        ),
        field_min_T=float(passive_field.min()),
        field_max_T=float(passive_field.max()),
        residual_projection=float(projection),
        residual_variance_explained=float(explained),
        fit_air=fit(air_probe, measured_probe),
        fit_air_and_passive=joint,
        with_passive_rms_T=float(
            np.sqrt(np.mean((with_passive - measured_probe) ** 2))
        ),
        upstream_matches_curated=bool(
            all(
                a["current_A"] == b["current_A"]
                for a, b in zip(
                    passive["loops"], passive_upstream["loops"], strict=False
                )
            )
        ),
    )

    # -- magnetics sign and cross-description agreement ----------------------
    curated_mag = magnetics(inputs.DATA, inputs.DD_VERSION, time)
    upstream_mag = magnetics(UPSTREAM, UPSTREAM_DD, time)
    poloidal = [
        i
        for i, name in enumerate(curated_mag["probe_names"])
        if name.startswith("WEST_BPOL")
    ]
    probe_difference = max(
        abs(curated_mag["probes"][i] - upstream_mag["probes"][i]) for i in poloidal
    )
    loop_ratio = [
        curated / upstream
        for curated, upstream in zip(
            curated_mag["loops"], upstream_mag["loops"], strict=False
        )
    ]
    loop_difference = max(
        abs(curated - upstream)
        for curated, upstream in zip(
            curated_mag["loops"], upstream_mag["loops"], strict=False
        )
    )
    loop_names = curated_mag["loop_names"]
    probe_count = len(poloidal)
    record["magnetics"] = dict(
        probe_count=probe_count,
        probe_max_abs_difference_T=float(probe_difference),
        loop_count=len(loop_names),
        loop_ratio_min=float(np.min(loop_ratio)),
        loop_ratio_max=float(np.max(loop_ratio)),
        loop_max_abs_difference_Wb=float(loop_difference),
        probe_correlation_with_model=float(
            np.corrcoef(air_probe, measured_probe)[0, 1]
        ),
        loop_correlation_with_model=float(np.corrcoef(air_loop, measured_loop)[0, 1]),
        loop_correlation_with_model_upstream_sign=float(
            np.corrcoef(air_loop, -measured_loop)[0, 1]
        ),
        loop_measured_mean_Wb=float(np.mean(measured_loop)),
        loop_measured_spread_Wb=float(measured_loop.max() - measured_loop.min()),
        loop_model_spread_Wb=float(air_loop.max() - air_loop.min()),
    )

    # -- what a free scale can absorb ---------------------------------------
    bz, br = greens_bz_br(
        points[:, 0, None], points[:, 1, None], filaments[0], filaments[1]
    )
    per_coil_size = filaments[0].size // len(census)
    columns = []
    coil_names = []
    for k, coil in enumerate(census):
        span = slice(k * per_coil_size, (k + 1) * per_coil_size)
        current = filaments[2][span]
        components = np.column_stack((br[:, span] @ current, bz[:, span] @ current))
        columns.append(measure.project(components, angles))
        coil_names.append(coil["name"])

    bands = []
    radius = points[:, 0]
    for label, mask in (
        ("inner R<2.0", radius < 2.0),
        ("mid 2.0<=R<2.6", np.logical_and(radius >= 2.0, radius < 2.6)),
        ("outer R>=2.6", radius >= 2.6),
    ):
        row = fit(air_probe[mask], measured_probe[mask])
        bands.append(
            dict(
                band=label,
                count=int(mask.sum()),
                gain=row["gains"][0],
                offset=row["offset"],
                rms=row["rms"],
                model_rms=float(np.sqrt(np.mean(air_probe[mask] ** 2))),
                measured_rms=float(np.sqrt(np.mean(measured_probe[mask] ** 2))),
            )
        )

    mirror = []
    for i, point in enumerate(points):
        target = np.array([point[0], -point[1]])
        distance = np.hypot(*(points - target).T)
        j = int(np.argmin(distance))
        if j == i or distance[j] > 0.01 or j < i:
            continue
        mirror.append(
            dict(
                upper=names[i],
                lower=names[j],
                gap_m=float(distance[j]),
                measured_upper_T=float(measured_probe[i]),
                measured_lower_T=float(measured_probe[j]),
                model_upper_T=float(air_probe[i]),
                model_lower_T=float(air_probe[j]),
                model_over_measured=(
                    float(air_probe[i] / measured_probe[i])
                    if abs(measured_probe[i]) > 1e-3
                    else None
                ),
            )
        )

    significant = np.abs(air_probe) > 1e-3
    ratio = measured_probe[significant] / air_probe[significant]
    total = float(np.sqrt(np.mean(measured_probe**2)))
    difference = air_probe - measured_probe
    record["strength"] = dict(
        offset_only=offset_only(measured_probe),
        as_built=dict(
            rms=float(np.sqrt(np.mean(difference**2))),
            relative_rms=float(np.sqrt(np.mean(difference**2)) / total),
        ),
        free_gain=fit(air_probe, measured_probe),
        free_gain_per_coil=dict(names=coil_names, **joint_fit(columns, measured_probe)),
        bands=bands,
        model_rms_T=float(np.sqrt(np.mean(air_probe**2))),
        measured_rms_T=total,
        ratio_percentiles=dict(
            percentiles=[5, 50, 95],
            measured_over_model=[
                float(value) for value in np.percentile(ratio, [5, 50, 95])
            ],
            count=int(significant.sum()),
        ),
        sign_agreement=int(np.sum(air_probe * measured_probe > 0)),
        probe_count=int(measured_probe.size),
        mirror_pairs=mirror,
    )

    # -- iron descriptions ---------------------------------------------------
    outlines = {}
    errors = {}
    comparisons = {}
    for label, path, dd_version in IRON_DESCRIPTIONS:
        try:
            outlines[label] = iron_core(path, dd_version)
        except Exception as exc:  # noqa: BLE001
            errors[label] = f"{type(exc).__name__}: {exc}"
    reference = outlines.get("57410 curated", [])
    for label, segments in outlines.items():
        worst_radius = 0.0
        worst_height = 0.0
        for mine, theirs in zip(reference, segments, strict=False):
            for a, b in zip(mine["radius"], theirs["radius"], strict=False):
                worst_radius = max(worst_radius, abs(a - b))
            for a, b in zip(mine["height"], theirs["height"], strict=False):
                worst_height = max(worst_height, abs(a - b))
        comparisons[label] = dict(
            segment_count=len(segments),
            total_area_m2=float(sum(segment["area_m2"] for segment in segments)),
            max_radius_difference_m=float(worst_radius),
            max_height_difference_m=float(worst_height),
            b_field_rows=len(segments[0]["b_field"]) if segments else 0,
        )
    record["iron"] = dict(
        descriptions=comparisons,
        errors=errors,
        segments=[
            dict(
                area_m2=segment["area_m2"],
                radius_span=[min(segment["radius"]), max(segment["radius"])],
                height_span=[min(segment["height"]), max(segment["height"])],
            )
            for segment in reference
        ],
    )

    outline, machine_row = measure.iron_outline()
    region, b_field, permeability, _limb = measure.iron_problem(outline)
    b_field = np.asarray(b_field)
    permeability = np.asarray(permeability)
    h_field = b_field / (MU0 * permeability)
    record["iron"]["machine"] = dict(
        target=str(machine_row["target"]),
        dd_version=machine_row["dd_version"],
        segment_count=len(outline.description.iron_segments),
        total_poloidal_area_m2=float(region.area),
        sections=[
            dict(
                region=item.region, stored=float(item.stored), filled=float(item.filled)
            )
            for item in outline.sections
        ],
        limb_width_m=float(outline.limb_width),
        limb_depth_m=float(outline.limb_depth),
        demagnetising_factor=float(outline.cross_field_factor),
    )
    record["material"] = dict(
        rows=int(b_field.size),
        b_field=[float(value) for value in b_field],
        permeability_relative=[float(value) for value in permeability],
        initial_permeability_relative=float(permeability[0]),
        peak_permeability_relative=float(np.max(permeability)),
        peak_at_T=float(b_field[int(np.argmax(permeability))]),
        permeability_at_6T=float(permeability[-1]),
        linear_region_end_T=float(np.max(b_field[b_field <= 1.2])),
        h_monotone=bool(np.all(np.diff(h_field) > 0)),
    )

    record["attribution"] = field_attribution.attribution_record(
        diagnostics, filaments, census, points, sel
    )
    record["contracts"] = contracts.evaluate(record)

    text = json.dumps(record, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n")
    contracts.require(record)
    summary = dict(
        circuits=record["coil_summary"]["curated_circuit_links"],
        supplies=record["coil_summary"]["curated_supply_count"],
        turns_mismatch=record["coil_summary"]["turns_mismatch_with_census"],
        max_current_difference_A=record["coil_summary"]["max_current_difference_A"],
        plasma_current_A=record["coil_summary"]["plasma_current_A"],
        probe_max_abs_difference_T=record["magnetics"]["probe_max_abs_difference_T"],
        loop_ratio=[
            record["magnetics"]["loop_ratio_min"],
            record["magnetics"]["loop_ratio_max"],
        ],
        probe_correlation_with_model=record["magnetics"][
            "probe_correlation_with_model"
        ],
        loop_correlation_with_model=record["magnetics"]["loop_correlation_with_model"],
        loop_correlation_upstream_sign=record["magnetics"][
            "loop_correlation_with_model_upstream_sign"
        ],
        coil_extent_ratio=[
            record["coil_geometry"]["width_ratio_min"],
            record["coil_geometry"]["width_ratio_max"],
        ],
        machine_equals_pulse=record["coil_geometry"]["machine_equals_pulse"],
        passive_loops=record["passive"]["loop_count"],
        passive_currents_A=[
            round(loop["current_A"], 4) for loop in record["passive"]["loops"]
        ],
        passive_field_rms_T=record["passive"]["field_rms_T"],
        passive_residual_variance_explained=record["passive"][
            "residual_variance_explained"
        ],
        free_gain=record["strength"]["free_gain"],
        as_built=record["strength"]["as_built"],
        band_gains=[(row["band"], row["gain"]) for row in record["strength"]["bands"]],
        iron_max_radius_difference_m={
            key: value["max_radius_difference_m"] for key, value in comparisons.items()
        },
        h_monotone=record["material"]["h_monotone"],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
