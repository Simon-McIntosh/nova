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

from nova.biot.toroidalaverage import average_toroidal_field
from scripts.iron_discrete_limbs.bricks import sample_bricks, sector_bricks
from scripts.prototypes.iron_limb_fill import bricks

MU0 = 4e-7 * np.pi
# The closed form is singular exactly on a brick edge; the displacement matches
# the discrete-limb measurement so no sample can land there.
DISPLACEMENT = np.array([1e-6, 2.3e-7, 1.7e-6])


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
        self.moment = sample_bricks(self.centres, self.half, boxes)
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
        grid = np.arange(step, radius.max() + step / 2, step)
        heights = np.full_like(grid, float(height))
        average = average_toroidal_field(
            lambda points: self.cartesian(
                np.hypot(points[:, 0], points[:, 1]),
                points[:, 2],
                np.arctan2(points[:, 1], points[:, 0]),
            ),
            grid,
            heights,
            count=count,
        )
        return grid, average.vertical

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
