"""Read the six MAST states with the production Shafranov contour functional.

The archived states and reconstruction scalars are the same inputs as the
combination discriminator. No fresh forward solve is needed to change the
observation on those states. Every row reports its forward-map residual rather
than implying the archived EFIT map is a converged Nova fixed point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import zarr

from benchmarks import shafranov_combination_discriminator as discriminator
from nova.database.filepath import repository_relative
from nova.equilibrium.observation import core_field_function_squared
from nova.jax.config import configure_dtypes
from nova.media import poloidal
from nova.media.ink import DEFAULT_INK, poloidal_axes, trace_axes

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRECTORY = (
    ROOT / "docs/figures/shafranov-observed-side/sos-observed-contour-integral"
)


def _artifact(figure, path):
    """Check and save this receipt's SVG using the existing media styles."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.get_window_extent(renderer)
    boxes = []
    for artist in figure.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        axes = artist.axes
        if axes is not None and not axes.axison and artist not in axes.texts:
            continue
        box = artist.get_window_extent(renderer)
        if not canvas.contains(box.x0, box.y0) or not canvas.contains(box.x1, box.y1):
            raise ValueError(f"figure text outside canvas: {artist.get_text()!r}")
        if any(box.overlaps(other) for other in boxes):
            raise ValueError(f"figure text overlaps: {artist.get_text()!r}")
        boxes.append(box)
    figure.savefig(path, format="svg")
    tree = ET.parse(path)
    tree.getroot().set("width", "31.1cm")
    tree.getroot().set(
        "height", f"{31.1 * figure.get_figheight() / figure.get_figwidth():.4f}cm"
    )
    tree.write(path, encoding="utf-8", xml_declaration=True)
    check = {"text_boxes": len(boxes), "canvas_inches": list(figure.get_size_inches())}
    print(f"FIGURE-CHECK {path.name}: no clipping or overlap", flush=True)
    plt.close(figure)
    relative = repository_relative(path)
    return {
        "path": relative,
        "src": "/nova/" + relative.removeprefix("docs/"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "check": check,
    }


def _poloidal_panel(profile, state, case, entry, path):
    """Compare null reads of the archived solved map on one physical level set."""
    wall = discriminator._wall_units(profile.operator)
    radius, height, field = discriminator._state_raster(profile, state, wall)
    topology = discriminator._state_topology(profile.operator, state)
    levels = discriminator.state_contour_levels(field, topology)
    figure, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    figure.subplots_adjust(left=0.06, right=0.94, bottom=0.1, top=0.9, wspace=0.12)
    reference_style = DEFAULT_INK.variant(axis_color="#929292", xpoint_color="#929292")
    solved_style = DEFAULT_INK.variant(
        axis_color=DEFAULT_INK.flux_color, xpoint_color=DEFAULT_INK.flux_color
    )
    tallies = []
    for axis, heading, style in zip(
        axes,
        ("archive nulls", "Nova null read"),
        (reference_style, solved_style),
        strict=True,
    ):
        poloidal.draw_flux_contours(axis, radius, height, field, levels, wall=wall)
        poloidal.draw_wall(axis, units=wall)
        poloidal_axes(axis)
        axis.text(
            0.5, 1.02, heading, transform=axis.transAxes, ha="center", fontsize=14
        )
        if heading == "archive nulls":
            axis_point, x_points = case["axis"], case["x_points"]
        else:
            axis_point, x_points = topology["axis_rz_m"], topology["x_point_rz_m"]
        tallies.append(
            poloidal.draw_nulls(
                axis,
                magnetic_axis=axis_point,
                x_points=np.asarray(x_points),
                style=style,
                contain=wall,
            )
        )
    artifact = _artifact(figure, path)
    artifact.update(
        {
            "levels_wb": levels.tolist(),
            "shared_levels": True,
            "wall_units": len(wall),
            "null_tallies": tallies,
            "archive_axis_rz_m": np.asarray(case["axis"]).tolist(),
            "archive_x_points_rz_m": np.asarray(case["x_points"]).tolist(),
            "nova_topology": topology,
            "caption": (
                f"MAST {entry['identity']}: the same archived solved flux map "
                "on shared physical levels; "
                "archive nulls in grey at left, Nova's null read in blue at "
                "right; triangles mark axes "
                "and filled crosses mark admitted saddles. Wall units keep "
                "their stored closure. "
                "Nova forward-map relative residual "
                f"{entry['forward_map_relative_residual']:.5g}; "
                "forward convergence is not assessed because no fresh forward "
                "solve was run."
            ),
        }
    )
    return artifact


def _strip(rows, path):
    """Compare the contour functional, profile moments and rescaled EFIT scalars."""
    figure, axis = plt.subplots(figsize=(14, 7.2))
    figure.subplots_adjust(left=0.22, right=0.97, bottom=0.16, top=0.82)
    trace_axes(axis)
    axis.spines["left"].set_visible(False)
    series = (
        ("efit_on_nova_convention", "EFIT on Nova radius", "D", "#929292", -0.15),
        ("profile_implied_combination", "profiles", "s", "#929292", 0.0),
        (
            "observed_contour_combination",
            "contour integral",
            "o",
            DEFAULT_INK.flux_color,
            0.15,
        ),
    )
    for key, label, marker, color, offset in series:
        axis.plot(
            [row[key] for row in rows],
            np.arange(len(rows)) + offset,
            linestyle="none",
            marker=marker,
            markersize=8,
            color=color,
            markerfacecolor="none" if marker == "D" else color,
            label=label,
            zorder=4 if key == "observed_contour_combination" else 2,
        )
    axis.set_yticks(
        np.arange(len(rows)),
        [
            row["identity"] + (" (refused)" if row["status"] == "refused" else "")
            for row in rows
        ],
        fontsize=14,
    )
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlabel(r"$\beta_p + l_i/2$", fontsize=16)
    axis.tick_params(axis="x", labelsize=14)
    figure.legend(loc="upper center", ncol=3, frameon=False, fontsize=14)
    artifact = _artifact(figure, path)
    artifact["caption"] = (
        "Each row compares the contour observation with the profile volume "
        "definition and EFIT's "
        "archived scalars rescaled onto Nova's volume-weighted major-radius "
        "convention. EFIT's "
        "raw scalar combination and the raw and rescaled differences remain "
        "in every row receipt. "
        "The implied denominator radii are near the boundary minor radius; "
        "the raw EFIT scalars "
        "are therefore not directly commensurate with Nova's definition. "
        "Z uses solved-state on all six rows. Refused observations have no "
        "contour marker and carry their cause in the row receipt."
    )
    return artifact


def _contour_health(profile, state, target_current, toroidal_volume):
    """Record the boundary and field checks needed to explain a refused row."""
    current, _measure, masks, topology, _amplitude = profile._integral_state(
        state, target_current=target_current
    )
    if profile.operator.moment_geometry is None:
        angles = jnp.linspace(0.0, 2.0 * jnp.pi, 2001, endpoint=False)
        reading = profile.operator._connectivity_read(
            state[: profile.operator.physical_node_number],
            topology,
            classify=False,
            angles=angles,
            n_ray=512,
        )
        radii = reading["radii"]
        points = topology.axis + radii[:, None] * jnp.stack(
            (jnp.cos(angles), jnp.sin(angles)), axis=1
        )
        count = jnp.where(
            reading["found"] & jnp.all(jnp.isfinite(radii)), angles.size, 0
        )
    else:
        points, count = profile._lcfs_polyline(state, masks, topology)
    points = np.asarray(points)
    count = int(count)
    bad = np.flatnonzero(~np.isfinite(points).all(axis=1))
    health = {
        "boundary_point_count": count,
        "boundary_capacity": len(points),
        "first_nonfinite_boundary_point": int(bad[0]) if bad.size else None,
        "toroidal_volume_finite": bool(np.isfinite(toroidal_volume)),
    }
    if count < 5:
        return health, "boundary reader did not return a complete finite contour"
    field = profile.operator.boundary_poloidal_field(
        state, jnp.asarray(points[:count]), target_current=target_current
    )
    for name, value in (("radial", field.radial), ("vertical", field.vertical)):
        bad = np.flatnonzero(~np.isfinite(np.asarray(value)))
        health[f"{name}_field_finite"] = not bool(bad.size)
        if bad.size:
            return health, f"non-finite {name} field at boundary point {bad[0]}"
    if not health["toroidal_volume_finite"]:
        return health, "non-finite solved-state toroidal volume term"
    if float(jnp.sum(current.cell_current)) == 0.0:
        return health, "zero plasma-current normalisation denominator"
    return health, "non-finite contour assembly despite finite boundary and fields"


def _comparison(entry, refusal_cause):
    """Keep a refused observation explicit instead of forming invalid differences."""
    observed = entry["magnetics_implied_combination"]
    accepted = observed is not None and np.isfinite(observed)
    rescaled = entry["commensurability"]["rescaled_efit_combination"]
    return {
        "status": "accepted" if accepted else "refused",
        "refusal_cause": None if accepted else refusal_cause,
        "observed_contour_combination": observed if accepted else None,
        "observed_minus_archived_efit": (
            observed - entry["efit_own_combination"] if accepted else None
        ),
        "efit_on_nova_convention": rescaled,
        "observed_minus_efit_on_nova_convention": (
            observed - rescaled if accepted else None
        ),
    }


def measure(directory):
    started = perf_counter()
    configure_dtypes()
    assert jax.config.jax_enable_x64 is True
    directory.mkdir(parents=True, exist_ok=True)
    selected = discriminator._selection()
    response_cache, carrier_evidence = discriminator.settled._persisted_response_cache(
        discriminator.settled.response_carrier.DEFAULT_CARRIER,
        discriminator.settled.response_carrier.DEFAULT_RECEIPT,
    )
    receipt = {
        "source_revision": discriminator._source_revision(),
        "devices": [str(device) for device in jax.devices()],
        "device_kinds": [device.device_kind for device in jax.devices()],
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "wall_hardware": jax.devices()[0].device_kind,
        "wall_scope": "input preparation, contour observations and SVG rendering",
        "wall_comparison": "P100 wall times on titan; not H200 timings",
        "state_source": (
            "archived EFIT solved states, unchanged from the six-row discriminator"
        ),
        "solve_policy": (
            "no fresh forward solve; change the observation on the same archived states"
        ),
        "toroidal_term_ruling": (
            "MAST has no usable calibrated diamagnetic loop; use solved-state"
        ),
        "carrier": discriminator.relative_carrier_evidence(carrier_evidence),
        "complete": False,
        "rows_receipt": [],
    }
    for (
        shot,
        row_index,
        case,
        profile,
        state,
        target_current,
    ) in discriminator._banked_rows(selected, response_cache):
        row_started = perf_counter()
        group = zarr.open_group(
            str(discriminator.settled.SHOT_STORE / f"{shot}.zarr"), mode="r"
        )[discriminator.EFIT_GROUP]
        entry = discriminator._row_document(
            profile,
            identity=f"{shot}/{row_index}",
            state=state,
            target_current=target_current,
            efit=discriminator._efit_scalars(group, row_index),
            boundary=np.asarray(case["boundary"], dtype=float),
        )
        _current, support, masks, topology, _amplitude = profile._integral_state(
            state, target_current=target_current
        )
        field_function_squared = core_field_function_squared(
            profile.source, masks, topology.flux_span
        )
        toroidal_volume = float(
            jnp.sum(
                field_function_squared
                / jnp.asarray(profile.lattice.node_radius) ** 2
                * support.volume
            )
        )
        residual = np.asarray(
            profile.operator.residual(state, target_current=target_current)
        )
        health, refusal_cause = _contour_health(
            profile, state, target_current, toroidal_volume
        )
        entry.update(_comparison(entry, refusal_cause))
        entry.update(
            {
                "contour_health": health,
                "forward_map_relative_residual": float(
                    np.max(np.abs(residual)) / case["span_wb"]
                ),
                "forward_converged": None,
                "toroidal_term": {
                    "source": "solved-state",
                    "value": toroidal_volume if np.isfinite(toroidal_volume) else None,
                    "units": "T2 m3",
                    "calibration": "no usable calibrated MAST loop",
                    "sign": (
                        "squared field, invariant under a simultaneous "
                        "toroidal-field sign reversal"
                    ),
                },
            }
        )
        entry["observation_wall_seconds"] = perf_counter() - row_started
        entry["wall_hardware"] = receipt["wall_hardware"]
        assert (
            profile.operator.prescribed_current_field.plasma_radial_response is not None
        )
        entry["state_panel"] = _poloidal_panel(
            profile, state, case, entry, directory / f"row-{shot}-{row_index}.svg"
        )
        receipt["rows_receipt"].append(entry)
        discriminator.write_row(directory, entry)
        (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(
            "CONTOUR-ROW "
            + json.dumps(
                {
                    key: entry[key]
                    for key in (
                        "identity",
                        "status",
                        "refusal_cause",
                        "observed_contour_combination",
                        "efit_own_combination",
                        "observed_minus_archived_efit",
                        "toroidal_term",
                    )
                }
            ),
            flush=True,
        )
    assert len(receipt["rows_receipt"]) == len(selected) == 6
    receipt["figure"] = _strip(
        receipt["rows_receipt"], directory / "combination-discriminator.svg"
    )
    receipt["wall_seconds"] = perf_counter() - started
    receipt["complete"] = True
    (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("CONTOUR-RECEIPT-DONE rows=6", flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--render-strip", action="store_true")
    args = parser.parse_args()
    if args.render_strip:
        path = args.directory / "receipt.json"
        receipt = json.loads(path.read_text())
        receipt["figure"] = _strip(
            receipt["rows_receipt"], args.directory / "combination-discriminator.svg"
        )
        receipt["figure"]["drawing_revision"] = discriminator._source_revision()
        path.write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        measure(args.directory)


if __name__ == "__main__":
    main()
