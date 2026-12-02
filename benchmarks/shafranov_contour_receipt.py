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

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import zarr

from benchmarks import shafranov_combination_discriminator as discriminator
from nova.database.filepath import repository_relative
from nova.equilibrium.observation import core_field_function_squared
from nova.jax.config import configure_dtypes
from nova.media import poloidal
from nova.media.ink import DEFAULT_INK, poloidal_axes, save_figure, trace_axes

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRECTORY = (
    ROOT / "docs/figures/shafranov-observed-side/sos-observed-contour-integral"
)


def _artifact(figure, path):
    check = save_figure(figure, path)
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
    figure.subplots_adjust(left=0.14, right=0.97, bottom=0.16, top=0.82)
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
        np.arange(len(rows)), [row["identity"] for row in rows], fontsize=14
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
        "Z uses solved-state on all six rows."
    )
    return artifact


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
        entry.update(
            {
                "observed_contour_combination": entry["magnetics_implied_combination"],
                "observed_minus_archived_efit": entry["magnetics_implied_combination"]
                - entry["efit_own_combination"],
                "efit_on_nova_convention": entry["commensurability"][
                    "rescaled_efit_combination"
                ],
                "observed_minus_efit_on_nova_convention": entry[
                    "magnetics_implied_combination"
                ]
                - entry["commensurability"]["rescaled_efit_combination"],
                "forward_map_relative_residual": float(
                    np.max(np.abs(residual)) / case["span_wb"]
                ),
                "forward_converged": None,
                "toroidal_term": {
                    "source": "solved-state",
                    "value": toroidal_volume,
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
        assert np.isfinite(entry["observed_contour_combination"])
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
    args = parser.parse_args()
    measure(args.directory)


if __name__ == "__main__":
    main()
