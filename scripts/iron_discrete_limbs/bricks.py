"""The brick representation both limb measurements sample onto the sector.

One implementation, imported by the discrete-limb measurement
(:mod:`scripts.iron_discrete_limbs.measure`) and by the WEST measurement
comparison (:mod:`scripts.west_measurement_validation.limbs`), so a correction
to the sector sampling reaches both.
"""

from __future__ import annotations

import numpy as np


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
