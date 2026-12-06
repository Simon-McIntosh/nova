"""Write the per-slice quantities a solve reads out of a machine entry.

A machine entry carries the description -- the coils, their turn counts, the sensor
geometry -- and, once a shot fills it, the values those sensors measured.  Two of
the per-slice quantities a solve consumes are tables rather than single signals,
and neither has a Data Dictionary structure of its own.

- The reconstruction's own loop table.  A loop's position lives in
  ``magnetics/flux_loop``, so the table is carried in a magnetics occurrence of its
  own rather than among the described sensors: a machine description already uses
  the occurrence index for the diagnostic sets it carries, and the default
  occurrence is the sensor set every generic magnetics reader reads.  The table's
  loops carry the dictionary's own ``poloidal_flux`` type, so nothing about the
  occurrence is private.
- The solve-input coil columns.  The dictionary's home for a coil current is
  ``pf_active/coil(i)/current``.  The statements a reader needs to recover the
  source's own column from that value -- the feed relation of a winding split into
  parallel circuits, and the columns the source could not provide -- ride in
  ``ids_properties/provenance`` because they are statements about the data rather
  than data.

The readers for both tables live in nova, on the solving side of the seam, because
they consume a written entry and author nothing.  This module only writes.
"""

from __future__ import annotations

from typing import Any, Sequence

import imas
import numpy as np

from nova.imas.reconstruction_loop import (
    RECONSTRUCTION_COMMENT,
    RECONSTRUCTION_LOOP_TYPE,
    RECONSTRUCTION_LOOP_TYPE_NAME,
    RECONSTRUCTION_TIME_MODE,
    ReconstructionLoop,
)


def new_reconstruction_magnetics(version: str) -> Any:
    """Return an empty magnetics IDS ready to carry the table on its own occurrence."""

    magnetics = imas.IDSFactory(version=version).magnetics()
    magnetics.ids_properties.homogeneous_time = RECONSTRUCTION_TIME_MODE
    return magnetics


def write_reconstruction_loop_table(
    magnetics: Any,
    loops: Sequence[ReconstructionLoop],
) -> None:
    """Write a reconstruction loop table into a magnetics occurrence of its own.

    The occurrence carries the table and nothing else, so the write replaces its
    ``flux_loop`` array rather than appending to it, and a second write states the
    same table size.
    """

    rows = tuple(loops)
    if not rows:
        raise ValueError("a reconstruction loop table needs at least one loop")
    names = [row.name for row in rows]
    if len(set(names)) != len(names):
        duplicate = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"reconstruction loop names repeat: {duplicate}")
    for row in rows:
        if not np.all(np.isfinite([row.radius, row.height, row.toroidal_span])):
            raise ValueError(
                f"reconstruction loop {row.name!r} carries a non-finite value"
            )

    magnetics.ids_properties.comment = RECONSTRUCTION_COMMENT
    flux_loop = magnetics.flux_loop
    if len(flux_loop) != len(rows):
        flux_loop.resize(len(rows))
    for entry, row in zip(flux_loop, rows, strict=True):
        entry.name = row.name
        entry.type.index = RECONSTRUCTION_LOOP_TYPE
        entry.type.name = RECONSTRUCTION_LOOP_TYPE_NAME
        entry.position.resize(2)
        entry.position[0].r = float(row.radius)
        entry.position[0].z = float(row.height)
        entry.position[0].phi = 0.0
        entry.position[1].r = float(row.radius)
        entry.position[1].z = float(row.height)
        entry.position[1].phi = float(row.toroidal_span)