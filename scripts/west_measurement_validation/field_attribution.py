"""Attribute the WEST 57410 probe misfit to named parts of the coil set.

The audit establishes that the coil inputs agree with every independent
description, so the residual cannot be charged to a turn count, a current or a
sign.  This driver measures where the modelled field comes from instead:

``share``
    each coil's projected contribution at every probe, so the central solenoid's
    share of the modelled field is a number rather than a description.
``flips``
    every single-coil current sign reversed, scored against the measurement, so
    a coil whose sign is wrong shows up as one flip near the as-built score
    rather than as a per-coil gain nobody reads.
``extent``
    the coil sections restored to the extents the pulse declares, instead of the
    5/6-of-section filament census the production field is built from.
``halves``
    the residual split above and below the midplane, which tells a radial or
    vertical model-form error from a uniform amplitude error.
``divertor``
    the divertor probes' measured and modelled values, because the low probes
    sit closest to the internal divertor coils.

Every arm is scored with the shared helpers in :mod:`measure`, so a flip row,
an extent row and the as-built row are comparable.

Run it with the repository environment::

    python -m scripts.west_measurement_validation.field_attribution --output <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nova.biot.greens import greens_bz_br
from scripts.west_measurement_validation import inputs, measure

# A probe counts as a divertor probe when its position is within this distance of
# a divertor coil centre, which is the neighbourhood the divertor coils dominate
# and where the residual is largest.
DIVERTOR_RADIUS_M = 0.30


def score(prediction, measured):
    """Return the offset-and-gain fit and the residuals of one arm."""
    offset, gain = measure.affine(prediction, measured)
    return dict(
        offset=offset,
        gain=gain,
        as_built=measure.residual(prediction, measured)["rms"],
        after_gain=measure.residual(
            measure.mapped(prediction, (offset, gain)), measured
        )["rms"],
    )


def columns(points, filaments, census, angles):
    """Return ``(names, columns)``: each coil's projected field at the probes."""
    per_coil = filaments[0].size // len(census)
    names = []
    values = []
    for index, coil in enumerate(census):
        span = slice(index * per_coil, (index + 1) * per_coil)
        bz, br = greens_bz_br(
            points[:, 0, None],
            points[:, 1, None],
            filaments[0][span][None],
            filaments[1][span][None],
        )
        current = filaments[2][span]
        components = np.column_stack((br @ current, bz @ current))
        values.append(measure.project(components, angles))
        names.append(str(coil["name"]))
    return names, values


def restored_filaments(filaments, census, declared):
    """Rebuild the filament set with each coil at its declared section extent."""
    per_coil = filaments[0].size // len(census)
    offset = np.arange(inputs.SUBDIVISION) / (inputs.SUBDIVISION - 1) - 0.5
    radius = []
    height = []
    amps = []
    for index, coil in enumerate(census):
        span = slice(index * per_coil, (index + 1) * per_coil)
        total = float(filaments[2][span].sum())
        row = declared[coil["name"]]
        grid_r, grid_z = np.meshgrid(
            coil["r"] + offset * row["width"], coil["z"] + offset * row["depth"]
        )
        r = grid_r.ravel()
        z = grid_z.ravel()
        radius.append(r)
        height.append(z)
        amps.append(np.full(r.size, total / r.size))
    return np.concatenate(radius), np.concatenate(height), np.concatenate(amps)


def halves(points, prediction, measured):
    """Return the residual rms above and below the midplane."""
    difference = np.asarray(measured) - np.asarray(prediction)
    upper = points[:, 1] > 0.0
    return dict(
        upper_rms_T=float(np.sqrt(np.mean(difference[upper] ** 2))),
        lower_rms_T=float(np.sqrt(np.mean(difference[~upper] ** 2))),
        upper_count=int(upper.sum()),
        lower_count=int((~upper).sum()),
    )


def attribution_record(diagnostics, filaments, census, points, selected):
    """Return the labelled contributions and the scored arms, as a record."""
    names = [probe["name"] for probe in selected]
    angles = np.array([probe["angle"] for probe in selected])
    measured = np.array([probe["measured"] for probe in selected])
    air = measure.project(
        inputs.evaluate(points, filaments), measure.probe_angles(diagnostics)
    )
    coil_names, coil_fields = columns(points, filaments, census, angles)
    residual = np.sum(coil_fields, axis=0) - air
    if np.max(np.abs(residual)) > 1e-12 * np.max(np.abs(air)):
        raise SystemExit("the per-coil columns do not reconstruct the air arm")

    record = dict(
        pulse=inputs.PULSE,
        time_s=float(inputs.TIME),
        probe_count=len(names),
        probe_names=names,
    )

    significant = np.abs(air) > 1e-3
    shares = []
    for name, field in zip(coil_names, coil_fields, strict=True):
        fraction = np.divide(field, air, out=np.zeros_like(field), where=significant)
        shares.append(
            dict(
                name=name,
                field_rms_T=float(np.sqrt(np.mean(field**2))),
                field_min_mT=float(np.abs(field).min() * 1e3),
                field_max_mT=float(np.abs(field).max() * 1e3),
                share_median=float(np.median(fraction[significant])),
                share_over_half=float(np.mean(np.abs(field) > 0.5 * np.abs(air))),
                dominant_at=int(np.sum(np.abs(field) > np.abs(air - field))),
            )
        )
    record["share"] = dict(coils=shares, solved_probes=int(significant.sum()))
    solenoid = next(row for row in shares if row["name"] == "A")
    magnitude = np.abs(coil_fields[coil_names.index("A")])
    at_half = magnitude > 0.5 * np.abs(air)
    solenoid["probes_over_half"] = int(at_half.sum())
    solenoid["over_half_field_min_mT"] = float(magnitude[at_half].min() * 1e3)
    solenoid["over_half_field_max_mT"] = float(magnitude[at_half].max() * 1e3)
    record["central_solenoid"] = solenoid

    nominal = score(air, measured)
    flips = []
    for name, field in zip(coil_names, coil_fields, strict=True):
        row = score(air - 2.0 * field, measured)
        row["name"] = name
        row["change_T"] = row["as_built"] - nominal["as_built"]
        row["worse"] = bool(row["as_built"] > nominal["as_built"])
        flips.append(row)
    record["flips"] = dict(
        as_built=nominal,
        rows=sorted(flips, key=lambda row: row["as_built"]),
        count=len(flips),
        worse_count=int(sum(row["worse"] for row in flips)),
        better_count=int(sum(not row["worse"] for row in flips)),
    )

    declared = inputs.coil_extents(inputs.DATA, inputs.DD_VERSION)
    restored = restored_filaments(filaments, census, declared)
    restored_probe = measure.project(
        inputs.evaluate(points, restored), measure.probe_angles(diagnostics)
    )
    record["extent"] = dict(
        as_built=nominal,
        restored=score(restored_probe, measured),
        coil_rows=[
            dict(
                name=coil["name"],
                census_width_m=float(coil["dr"]),
                census_depth_m=float(coil["dz"]),
                declared_width_m=float(declared[coil["name"]]["width"]),
                declared_depth_m=float(declared[coil["name"]]["depth"]),
            )
            for coil in census
        ],
    )

    record["halves"] = halves(points, air, measured)
    divertor_centres = np.array(
        [
            [coil["r"], coil["z"]]
            for coil in census
            if coil["name"].startswith("Divertor")
        ]
    )
    spacing = np.hypot(
        points[:, 0, None] - divertor_centres[None, :, 0],
        points[:, 1, None] - divertor_centres[None, :, 1],
    )
    divertor = np.min(spacing, axis=1) < DIVERTOR_RADIUS_M
    rows = []
    for index in np.flatnonzero(divertor):
        rows.append(
            dict(
                name=names[index],
                radius_m=float(points[index, 0]),
                height_m=float(points[index, 1]),
                measured_T=float(measured[index]),
                modelled_T=float(air[index]),
                residual_T=float(measured[index] - air[index]),
            )
        )
    record["divertor"] = dict(count=len(rows), probes=rows)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)

    diagnostics = inputs.diagnostics()
    filaments = inputs.filaments()
    census = inputs.coil_census()
    points = measure.probe_points(diagnostics)
    selected = [probe for probe in diagnostics["probes"] if not probe["toroidal"]]
    record = attribution_record(diagnostics, filaments, census, points, selected)
    text = json.dumps(record, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(text + "\n")
    print(
        json.dumps(
            dict(
                central_solenoid=record["central_solenoid"],
                flips=dict(
                    count=record["flips"]["count"],
                    better=record["flips"]["better_count"],
                    worse=record["flips"]["worse_count"],
                    best=record["flips"]["rows"][0],
                ),
                extent=record["extent"],
                halves=record["halves"],
                divertor_count=record["divertor"]["count"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
