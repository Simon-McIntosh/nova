"""Rebuild each WEST return limb as the six-images brick sector.

The axisymmetric iron carries a limb as a smeared ring.  This module samples
the solved limb magnetisation into the brick sector the limb-geometry decision
fixes (0.800 m toroidal by 1.200 m radial) and images that one sector through
the six rotations, which is the representation ``icm-discrete-limbs`` measured
at 1.5 to 1.8 % below the axisymmetric limb field.  Nothing is rescaled: each
brick carries the solved limb's own moment.
"""

from __future__ import annotations

import numpy as np

from scripts.prototypes.iron_limb_fill import bricks

MU0 = 4e-7 * np.pi
# The closed form is singular exactly on a brick edge; the displacement matches
# the discrete-limb measurement so no sample can land there.
DISPLACEMENT = np.array([1e-6, 2.3e-7, 1.7e-6])


def sector_bricks(bounds, width, size):
    """Return brick centres and the half-edge for one limb's phi = 0 sector."""
    rmin, zmin, rmax, zmax = bounds
    x = np.arange(rmin + size / 2, rmax, size)
    y = np.arange(-width / 2 + size / 2, width / 2, size)
    z = np.arange(zmin + size / 2, zmax, size)
    xx, yy, zz = (a.ravel() for a in np.meshgrid(x, y, z, indexing="ij"))
    return np.column_stack((xx, yy, zz)), np.full(3, size / 2)


def sample_moment(centres, half, boxes):
    """Average the limb magnetisation over each brick, resolved to Cartesian.

    ``boxes`` gives ``(Rmin, Rmax, Zmin, Zmax, M_R, M_Z)`` per limb cell.  The
    overlap-weighted mean reproduces the cell integral, which a nearest-centre
    sample does not, so the sector carries the limb's dipole without a scale
    factor.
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


class LimbModel:
    """The discrete limb field of a solved axisymmetric limb state."""

    def __init__(self, solution, limb, width, size=0.10):
        centroids = np.asarray(solution._mesh.centroids)
        mask = limb.covered(centroids)
        if not mask.any():
            raise ValueError("the limb box covers no cell of the solved mesh")
        magnetisation = np.asarray(solution.iron_magnetisation)[mask]
        polygons = np.asarray(solution._mesh.polygons, dtype=object)[mask]
        boxes = []
        for polygon, (radial, vertical) in zip(polygons, magnetisation, strict=True):
            vertices = np.asarray(polygon, dtype=float)
            boxes.append(
                (
                    vertices[:, 0].min(),
                    vertices[:, 0].max(),
                    vertices[:, 1].min(),
                    vertices[:, 1].max(),
                    radial,
                    vertical,
                )
            )
        self.centres, self.half = sector_bricks(limb.bounds, width, size)
        self.moment = sample_moment(self.centres, self.half, boxes)
        self.size = size
        self.cells = int(mask.sum())

    def cartesian(self, radius, height, azimuth):
        """Return the Cartesian brick field at ``(R, phi, Z)`` points."""
        radius = np.asarray(radius, dtype=float)
        height = np.asarray(height, dtype=float)
        azimuth = np.asarray(azimuth, dtype=float)
        points = np.column_stack(
            (radius * np.cos(azimuth), radius * np.sin(azimuth), height)
        )
        response = bricks.response(
            points + DISPLACEMENT, self.centres, self.half, mirror=False
        )
        return MU0 * (response @ self.moment.reshape(-1)).reshape(-1, 3)

    def cylindrical(self, radius, height, azimuth):
        """Return ``(B_R, B_phi, B_Z)`` of the discrete limbs at the points."""
        field = self.cartesian(radius, height, azimuth)
        cosine, sine = np.cos(azimuth), np.sin(azimuth)
        return np.column_stack(
            (
                field[:, 0] * cosine + field[:, 1] * sine,
                -field[:, 0] * sine + field[:, 1] * cosine,
                field[:, 2],
            )
        )

    def averaged_vertical(self, radius, height, step=0.15, count=12):
        """Return the azimuthally averaged B_Z [T] on a radial line at height Z."""
        radius = np.asarray(radius, dtype=float)
        height = float(height)
        grid = np.arange(step, radius.max() + step / 2, step)
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        points_r = np.repeat(grid, count)
        points_phi = np.tile(angles, len(grid))
        vertical = self.cartesian(points_r, np.full_like(points_r, height), points_phi)[
            :, 2
        ]
        return grid, vertical.reshape(len(grid), count).mean(axis=1)

    def averaged_flux(self, radius, height, step=0.15, count=12):
        """Return the toroidally averaged poloidal flux [Wb] at each radius.

        A flux loop is a ring around the torus, so it sees the toroidal average
        of the field: the m = 0 part of B_Z integrated from the axis,
        ``psi(R) = int_0^R 2 pi R' <B_Z>(r', Z) dr'``.
        """
        radius = np.asarray(radius, dtype=float)
        heights = np.asarray(height, dtype=float)
        result = np.empty(len(radius))
        for index, (target, z) in enumerate(zip(radius, heights, strict=True)):
            grid, vertical = self.averaged_vertical(radius, z, step=step, count=count)
            grid = grid[grid <= target]
            vertical = vertical[: len(grid)]
            result[index] = np.sum(2 * np.pi * grid * vertical * step)
        return result
