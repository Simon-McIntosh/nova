"""Measure the field of WEST's six discrete iron limbs against their smear.

The axisymmetric iron model replaces the six discrete return limbs by a ring
whose toroidal fill fraction preserves the section per radian. That is right
for the toroidal average far from the legs and wrong near them. This module
solves the true flat outline once, takes the limb magnetisation, and rebuilds
the six limbs from one sixty-degree sector of uniformly magnetised bricks (the
closed-form brick tensor of the chapter prototype). It reports

1. the phi-resolved midplane |B| along a radial line behind a limb (phi = 0)
   and between two limbs (phi = pi/6),
2. the toroidal average of the discrete six-limb field, compared with the
   axisymmetric limb field beyond 2 m from the limbs, and
3. the axisymmetric smear at phi = 0 and phi = pi/6, whose behind-versus-between
   difference is a round-off zero that the discrete limbs must exceed.

Run on one GPU allocation: ``python -m scripts.iron_discrete_limbs.measure
--output <dir>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
from pathlib import Path
from time import perf_counter

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402
import numpy as np  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from nova.biot.toroidalaverage import average_toroidal_field  # noqa: E402
from scripts.iron_limb_production.outline import (  # noqa: E402
    DD_VERSION,
    MACHINE,
    SOURCE,
    SOURCE_SHA256,
    material,
    models,
    outline,
    save,
    source_field,
)
from scripts.prototypes.iron_limb_fill import bricks  # noqa: E402

MU0 = 4e-7 * np.pi
BEHIND = 0.0
BETWEEN = np.pi / 6.0
ROUND_OFF = 1e-12
# The closed form is singular exactly on a brick edge; displace every target by
# about a micrometre so no sample lands there.
DISPLACEMENT = np.array([1e-6, 2.3e-7, 1.7e-6])


def sector_bricks(bounds, width, size):
    """Return brick centres and half-edge for the phi = 0 half of one limb.

    ``bounds`` is the limb region's ``(Rmin, Zmin, Rmax, Zmax)``. The sector
    spans both halves of the midplane, because the solved limb magnetisation is
    not up-down symmetric; only the six rotations are imaged.
    """
    rmin, zmin, rmax, zmax = bounds
    x = np.arange(rmin + size / 2, rmax, size)
    y = np.arange(-width / 2 + size / 2, width / 2, size)
    z = np.arange(zmin + size / 2, zmax, size)
    xx, yy, zz = (a.ravel() for a in np.meshgrid(x, y, z, indexing="ij"))
    return np.column_stack((xx, yy, zz)), np.full(3, size / 2)


def sample_bricks(centres, half, boxes):
    """Average the iron magnetisation over each brick from the cells it covers.

    ``boxes`` gives ``(Rmin, Rmax, Zmin, Zmax, M_R, M_Z)`` per limb cell, and a
    brick takes the overlap-weighted mean of the cells whose section it
    intersects, resolved at the brick's own azimuth into a Cartesian moment.
    An overlap-weighted average reproduces the cell integral exactly, which a
    nearest-centre sample does not, so the sector carries the limb's own dipole
    without a scale factor.
    """
    radius = np.hypot(centres[:, 0], centres[:, 1])
    azimuth = np.arctan2(centres[:, 1], centres[:, 0])
    moment = np.zeros((len(centres), 3))
    coverage = np.zeros(len(centres))
    norm = (2 * half[0]) * (2 * half[2])
    for rmin, rmax, zmin, zmax, radial, vertical in boxes:
        dr = np.clip(
            np.minimum(radius + half[0], rmax) - np.maximum(radius - half[0], rmin),
            0.0,
            None,
        )
        dz = np.clip(
            np.minimum(centres[:, 2] + half[2], zmax)
            - np.maximum(centres[:, 2] - half[2], zmin),
            0.0,
            None,
        )
        weight = dr * dz / norm
        coverage += weight
        moment[:, 0] += weight * radial * np.cos(azimuth)
        moment[:, 1] += weight * radial * np.sin(azimuth)
        moment[:, 2] += weight * vertical
    return moment / np.maximum(coverage, 1e-12)[:, None]


def cylindrical(field, points):
    """Resolve a Cartesian field at points into ``(B_R, B_phi, B_Z)``."""
    radius = np.hypot(points[:, 0], points[:, 1])
    safe = np.where(radius > 0, radius, 1.0)
    radial = (field[:, 0] * points[:, 0] + field[:, 1] * points[:, 1]) / safe
    toroidal = (-field[:, 0] * points[:, 1] + field[:, 1] * points[:, 0]) / safe
    return np.column_stack((radial, toroidal, field[:, 2]))


def ring_points(radius, height, angle):
    """Return Cartesian points on one azimuth along a radial line."""
    return np.column_stack(
        (radius * np.cos(angle), radius * np.sin(angle), np.full_like(radius, height))
    )


def air_line(external, radius, height):
    """Return the axisymmetric air field ``(B_R, B_Z)`` on a radial line.

    ``external`` evaluates the axisymmetric coil and plasma sources on
    ``(R, Z)`` pairs, so it is called once per radius and is independent of
    azimuth; resolving it per azimuth with ``(x, y)`` as ``(R, Z)`` would
    evaluate the height as a function of the angle.
    """
    return external(np.column_stack((radius, np.full_like(radius, height))))


def cartesian_air(air, radius, angle):
    """Resolve an axisymmetric air field onto the Cartesian ring points."""
    return np.column_stack(
        (air[:, 0] * np.cos(angle), air[:, 0] * np.sin(angle), air[:, 1])
    )


def axisymmetric_total(currents, air, radius, height, angle):
    """Return |B| of the axisymmetric limb field plus air on one azimuth.

    Both the air field and the limb field are azimuth independent, so
    evaluating this at two azimuths returns the same magnitude up to
    round-off. That identity is the negative control for the discrete limbs.
    """
    axisym = currents.field(np.column_stack((radius, np.full_like(radius, height))))
    air_cartesian = cartesian_air(air, radius, angle)
    iron_cartesian = np.column_stack(
        (axisym[:, 0] * np.cos(angle), axisym[:, 0] * np.sin(angle), axisym[:, 1])
    )
    return np.linalg.norm(air_cartesian + iron_cartesian, axis=1)


def measure(record, output):
    """Solve the true outline and measure the six discrete limbs."""
    assert SOURCE.is_file(), SOURCE
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256
    with SOURCE.open("rb") as stream:
        data = pickle.load(stream)
    external = source_field(data)
    source = outline()
    b_field, permeability = material(source)
    true = models(source)["true"]
    limb = next(item for item in source.regions if item.kind == "limb")

    record["outline"] = dict(
        source=str(MACHINE),
        dd_version=DD_VERSION,
        gap_input=source.gap_input,
        limb_width_m=source.limb_width,
        limb_depth_m=source.limb_depth,
        limb_arm_gap_m=source.limb_arm_gap,
        cross_field_factor=source.cross_field_factor,
        regions=[item.name for item in source.regions],
    )
    record["limb"] = dict(name=limb.name, bounds=[float(v) for v in limb.bounds])
    record["edge_radius_m"] = float(
        np.asarray(data.get("edge", limb.bounds[0])).ravel()[0]
    )
    record["west_source_sha256"] = SOURCE_SHA256
    record["west_time_s"] = float(data["time"])

    started = perf_counter()
    saved = output / "solution.pkl"
    if record["reuse_solution"] and saved.is_file():
        with saved.open("rb") as stream:
            solution = pickle.load(stream)
        record["solve"] = dict(
            cells=solution.cell_count,
            converged=bool(solution.converged),
            iterations=int(solution.iterations),
            residual_history=list(solution.residual_history),
            seconds=None,
            reused=True,
            device=record["device"],
        )
    else:
        solution = iron.solve_magnetisation(
            true["region"],
            external,
            b_field,
            permeability,
            cell_size=record["cell_size_m"],
            fill_fraction=true["fill_fraction"],
            cross_field_factor=true["cross_field_factor"],
            basis="linear",
            max_iterations=record["max_iterations"],
            tolerance=record["tolerance"],
        )
        record["solve"] = dict(
            cells=solution.cell_count,
            converged=bool(solution.converged),
            iterations=int(solution.iterations),
            residual_history=list(solution.residual_history),
            seconds=perf_counter() - started,
            reused=False,
            device=record["device"],
        )
        with saved.open("wb") as stream:
            pickle.dump(solution, stream)
    assert solution.converged, record["solve"]
    record["solve"]["residual_floor"] = float(solution.residual_history[-1])
    save(output / "summary.json", record)

    cell_centroids = np.asarray(solution._mesh.centroids)
    fill = np.asarray(solution.fill_fraction)
    magnetisation = np.asarray(solution.magnetisation)
    limb_cells = limb.covered(cell_centroids)
    assert limb_cells.any(), "no limb cells on the true outline"
    limb_centroids = cell_centroids[limb_cells]
    iron_moment = magnetisation[limb_cells] / fill[limb_cells][:, None]
    record["limb_cells"] = int(limb_cells.sum())
    record["limb_moment_A_m"] = dict(
        radial_mean=float(iron_moment[:, 0].mean()),
        vertical_mean=float(iron_moment[:, 1].mean()),
        radial_abs_mean=float(np.abs(iron_moment[:, 0]).mean()),
        vertical_abs_mean=float(np.abs(iron_moment[:, 1]).mean()),
        radial_to_vertical=float(
            np.abs(iron_moment[:, 0]).mean()
            / max(np.abs(iron_moment[:, 1]).mean(), 1e-30)
        ),
    )
    upper = limb_centroids[:, 1] > 0.0
    half_weight = (
        np.asarray(solution._mesh.areas)[limb_cells] * fill[limb_cells]
    ) * limb_centroids[:, 0]
    upper_dipole = 2.0 * np.pi * np.sum(half_weight[upper] * iron_moment[upper, 1])
    lower_dipole = 2.0 * np.pi * np.sum(half_weight[~upper] * iron_moment[~upper, 1])
    record["limb_moment_halves"] = dict(
        cells_upper=int(upper.sum()),
        cells_lower=int((~upper).sum()),
        upper_axial_dipole_A_m2=float(upper_dipole),
        lower_axial_dipole_A_m2=float(lower_dipole),
        upper_to_lower=float(upper_dipole / lower_dipole),
    )

    # Axisymmetric limb field: bound currents of the limb cells alone, the
    # toroidal-average smear of the six limbs.
    coefficients = np.asarray(solution.linear_coefficients).copy()
    coefficients[:, ~limb_cells, :] = 0.0
    limb_currents = solution.bound_currents().set_currents(coefficients.reshape(-1))

    radius = np.linspace(
        record["edge_radius_m"], record["radius_max_m"], record["radius_count"]
    )
    height = 0.0

    centres, half = sector_bricks(limb.bounds, source.limb_width, record["brick_m"])
    boxes = []
    for column, index in enumerate(np.flatnonzero(limb_cells)):
        vertices = np.asarray(solution._mesh.polygons[index], dtype=float)
        x0, y0 = vertices.min(axis=0)
        x1, y1 = vertices.max(axis=0)
        radial, vertical = iron_moment[column]
        boxes.append((x0, x1, y0, y1, radial, vertical))
    moment = sample_bricks(centres, half, boxes)
    record["bricks"] = dict(count=int(len(centres)), edge_m=record["brick_m"])
    print(f"BRICKS {len(centres)} at {record['brick_m']} m", flush=True)

    # The sector represents the iron the limb cells carry, so its axial dipole
    # must reproduce the cell integral with no scale factor. The sector is a
    # straight 0.8 m bar, so a brick at |y| > 0 sits at a radius larger than its
    # axis coordinate, and that curvature is the one difference the comparison
    # of equal iron does not remove. Sampling each brick at its axis radius
    # isolates it: that ratio tests the iron each brick carries, the as-built
    # ratio measures the curvature, and neither is scaled away.
    limb_areas = np.asarray(solution._mesh.areas)[limb_cells]
    limb_radius = limb_centroids[:, 0]
    cell_dipole = (
        2.0
        * np.pi
        * np.sum(
            (limb_areas * fill[limb_cells] * limb_radius)[:, None] * iron_moment, axis=0
        )
    )
    brick_dipole = bricks.SECTORS * record["brick_m"] ** 3 * moment.sum(axis=0)
    axis_centres = centres.copy()
    axis_centres[:, 1] = 0.0
    axis_moment = sample_bricks(axis_centres, half, boxes)
    axis_dipole = bricks.SECTORS * record["brick_m"] ** 3 * axis_moment.sum(axis=0)
    axial_ratio = float(np.abs(brick_dipole[2]) / np.abs(cell_dipole[1]))
    axis_ratio = float(np.abs(axis_dipole[2]) / np.abs(cell_dipole[1]))
    assert abs(axis_ratio - 1.0) < 0.01, (
        f"the sampled bricks carry {axis_ratio:.4f} of the cell iron dipole"
    )
    record["moment"] = dict(
        cell_dipole_A_m2=cell_dipole.tolist(),
        brick_dipole_A_m2=brick_dipole.tolist(),
        axial_ratio=axial_ratio,
        axis_radius_ratio=axis_ratio,
        brick_count=int(len(moment)),
    )
    print(
        "MOMENT "
        + json.dumps(
            {
                "cell_dipole_A_m2": cell_dipole.tolist(),
                "brick_dipole_A_m2": brick_dipole.tolist(),
                "axial_ratio": axial_ratio,
                "axis_radius_ratio": axis_ratio,
            }
        ),
        flush=True,
    )

    def iron_cartesian(points):
        response = bricks.response(points + DISPLACEMENT, centres, half, mirror=False)
        field = MU0 * (response @ moment.reshape(-1)).reshape(-1, 3)
        assert np.isfinite(field).all(), "brick field is not finite"
        return field

    air = air_line(external, radius, height)
    # The radial line crosses the limb section itself, where the closed-form
    # brick field is dominated by its own near field and is singular exactly on
    # a brick edge. The toroidal average is therefore taken in free space only.
    average_radius = radius[radius > limb.bounds[2] + record["average_margin_m"]]
    record["average_radius_m"] = average_radius.tolist()

    # 1. phi-resolved midplane |B| behind a limb and between two limbs.
    resolved = {}
    for name, angle in (("behind", BEHIND), ("between", BETWEEN)):
        points = ring_points(radius, height, angle)
        iron_field = iron_cartesian(points)
        iron_cylindrical = cylindrical(iron_field, points)
        total = cartesian_air(air, radius, angle) + iron_field
        resolved[name] = dict(
            angle_rad=angle,
            iron_magnitude_T=np.linalg.norm(iron_cylindrical, axis=1).tolist(),
            iron_radial_T=iron_cylindrical[:, 0].tolist(),
            iron_vertical_T=iron_cylindrical[:, 2].tolist(),
            total_radial_T=cylindrical(total, points)[:, 0].tolist(),
            total_magnitude_T=np.linalg.norm(total, axis=1).tolist(),
        )
        print(f"RESOLVED {name} R0={radius[0]:.4f} R1={radius[-1]:.4f}", flush=True)
    record["resolved"] = dict(
        radius=radius.tolist(),
        inside_limb=((radius >= limb.bounds[0]) & (radius <= limb.bounds[2])).tolist(),
        air_radial_T=air[:, 0].tolist(),
        air_vertical_T=air[:, 1].tolist(),
        **resolved,
    )

    # 2. Toroidal average of the discrete six-limb field against the
    #    axisymmetric limb field, at the midplane and off it.
    averaged = {}
    for sample_height in record["heights_m"]:
        discrete = average_toroidal_field(
            iron_cartesian,
            average_radius,
            np.array([sample_height]),
            count=record["average_count"],
        )
        discrete_field = np.column_stack(
            (discrete.radial, discrete.toroidal, discrete.vertical)
        )
        axisym_rz = limb_currents.field(
            np.column_stack(
                (average_radius, np.full_like(average_radius, sample_height))
            )
        )
        axisym_field = np.column_stack(
            (axisym_rz[:, 0], np.zeros(len(average_radius)), axisym_rz[:, 1])
        )
        beyond = average_radius > limb.bounds[2] + record["agreement_offset_m"]
        difference = np.linalg.norm(discrete_field - axisym_field, axis=1)
        magnitude = np.maximum(np.linalg.norm(axisym_field, axis=1), 1e-30)
        vertical = np.abs(discrete.vertical - axisym_field[:, 2]) / np.maximum(
            np.abs(axisym_field[:, 2]), 1e-30
        )
        averaged[f"{sample_height:.3f}"] = dict(
            height_m=sample_height,
            discrete_radial_T=discrete.radial.tolist(),
            discrete_toroidal_T=discrete.toroidal.tolist(),
            discrete_vertical_T=discrete.vertical.tolist(),
            residual_rms_T=discrete.residual_rms.tolist(),
            axisymmetric_radial_T=axisym_field[:, 0].tolist(),
            axisymmetric_vertical_T=axisym_field[:, 2].tolist(),
            relative_difference=(difference / magnitude).tolist(),
            vertical_relative_difference=vertical.tolist(),
            beyond_mask=beyond.tolist(),
            beyond_max_relative=float((difference / magnitude)[beyond].max()),
            beyond_max_vertical_relative=float(vertical[beyond].max()),
            beyond_median_vertical_ratio=float(
                np.nanmedian((discrete.vertical / axisym_field[:, 2])[beyond])
            ),
            overall_max_relative=float((difference / magnitude).max()),
        )
        sample = averaged[f"{sample_height:.3f}"]
        print(
            f"AVERAGE height={sample_height:.2f} "
            f"beyond_max_relative={sample['beyond_max_relative']:.4f} "
            f"vertical_ratio={sample['beyond_median_vertical_ratio']:.4f}",
            flush=True,
        )
    record["average"] = dict(
        beyond_offset_m=record["agreement_offset_m"],
        height_samples=averaged,
    )
    record["average"]["relative_difference"] = averaged[
        f"{record['heights_m'][0]:.3f}"
    ]["relative_difference"]
    record["average"]["beyond_mask"] = averaged[f"{record['heights_m'][0]:.3f}"][
        "beyond_mask"
    ]

    # 3. Negative control: the axisymmetric smear has no behind-versus-between
    #    difference at all; the discrete limbs must exceed the round-off zero.
    smear_behind = axisymmetric_total(limb_currents, air, radius, height, BEHIND)
    smear_between = axisymmetric_total(limb_currents, air, radius, height, BETWEEN)
    outside = radius > limb.bounds[2] + record["average_margin_m"]
    discrete_iron = np.abs(
        np.asarray(resolved["behind"]["iron_magnitude_T"])
        - np.asarray(resolved["between"]["iron_magnitude_T"])
    )[outside]
    discrete_total = np.abs(
        np.asarray(resolved["behind"]["total_magnitude_T"])
        - np.asarray(resolved["between"]["total_magnitude_T"])
    )[outside]
    smear_difference = np.abs(smear_behind - smear_between)[outside]
    record["control"] = dict(
        outside_limb_mask=outside.tolist(),
        discrete_iron_max_difference_T=float(discrete_iron.max()),
        discrete_iron_mean_difference_T=float(discrete_iron.mean()),
        discrete_total_max_difference_T=float(discrete_total.max()),
        discrete_total_mean_difference_T=float(discrete_total.mean()),
        smear_max_difference_T=float(smear_difference.max()),
        exceeds_round_off=bool(discrete_iron.max() > ROUND_OFF),
        smear_within_round_off=bool(smear_difference.max() <= ROUND_OFF),
        midplane_axisymmetric_radial_max_T=float(
            np.abs(
                np.asarray(
                    averaged[f"{record['heights_m'][0]:.3f}"]["axisymmetric_radial_T"]
                )
            ).max()
        ),
    )

    record["phase"] = "complete"
    save(output / "summary.json", record)
    print(
        "SUMMARY "
        + json.dumps(
            {
                "solve": record["solve"],
                "bricks": record["bricks"],
                "average": {
                    key: dict(
                        beyond_max_relative=value["beyond_max_relative"],
                        beyond_max_vertical_relative=value[
                            "beyond_max_vertical_relative"
                        ],
                        beyond_median_vertical_ratio=value[
                            "beyond_median_vertical_ratio"
                        ],
                    )
                    for key, value in averaged.items()
                },
                "control": record["control"],
            }
        ),
        flush=True,
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell-size", type=float, default=0.10)
    parser.add_argument("--brick", type=float, default=0.10)
    parser.add_argument("--radius-max", type=float, default=16.0)
    parser.add_argument("--radius-count", type=int, default=65)
    parser.add_argument("--average-count", type=int, default=96)
    parser.add_argument("--agreement-offset", type=float, default=2.0)
    parser.add_argument("--heights", type=float, nargs="+", default=[0.0, 0.6])
    parser.add_argument("--average-margin", type=float, default=0.5)
    parser.add_argument("--reuse-solution", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=40)
    parser.add_argument("--tolerance", type=float, default=2e-4)
    args = parser.parse_args()
    assert jax.config.jax_enable_x64
    device = jax.devices()[0]
    # Only the solve is priced on a device here; a run that reuses a saved
    # solution rebuilds the brick field, which is a numpy sum over a mesh.
    if not args.reuse_solution:
        assert device.platform == "gpu", device
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    module = Path(iron.__file__).resolve()
    assert module.is_relative_to(Path.cwd().resolve()), module
    args.output.mkdir(parents=True, exist_ok=True)
    record = dict(
        revision=revision,
        module=str(module),
        cwd=str(Path.cwd().resolve()),
        command=" ".join([__file__, *__import__("sys").argv[1:]]),
        device=device.device_kind,
        cell_size_m=args.cell_size,
        brick_m=args.brick,
        sector_images="six rotations, both halves",
        radius_max_m=args.radius_max,
        radius_count=args.radius_count,
        average_count=args.average_count,
        agreement_offset_m=args.agreement_offset,
        heights_m=args.heights,
        average_margin_m=args.average_margin,
        reuse_solution=args.reuse_solution,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
        phase="solving",
    )
    save(args.output / "summary.json", record)
    print("PROVENANCE " + json.dumps(record), flush=True)
    measure(record, args.output)


if __name__ == "__main__":
    main()
