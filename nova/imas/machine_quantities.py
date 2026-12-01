"""The per-slice quantities a solve reads out of a machine entry.

A machine entry carries the description -- the coils, their turn counts, the sensor
geometry -- and, once a shot fills it, the values those sensors measured.  Two of
the per-slice quantities a solve consumes are tables rather than single signals,
and neither has a Data Dictionary structure of its own.

- The reconstruction's own loop table.  A loop's geometry lives in
  ``magnetics/flux_loop``, so the table is carried there as further entries under a
  private type index; the dictionary reserves negative indices for a source's own
  values.  The described loops keep their own type indices, so a reader of the
  description sees the same loops it saw before the table was written.
- The solve-input coil columns.  The dictionary's home for a coil current is
  ``pf_active/coil(i)/current``.  The statements a reader needs to recover the
  source's own column from that value -- the feed relation of a winding split into
  parallel circuits, and the columns the source could not provide -- ride in
  ``ids_properties/provenance`` because they are statements about the data rather
  than data.

Every reader here returns ``None`` when the entry carries nothing for the
quantity.  A coil column a source could not provide is named beside its reason, so
a consumer reads it as absent and knows why rather than finding a zero, and a coil
that is neither written nor named is reported as unaccounted for instead of being
passed over.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from nova.imas.entry_quantities import (
    read_absent_coil_columns,
    read_coil_feed_relation,
)

RECONSTRUCTION_LOOP_TYPE = -1
"""Dictionary loop-type index the reconstruction's own loop table is written under.

The dictionary reserves negative indices for values a source defines, and the
described loops occupy the positive indices, so this value cannot collide with a
loop the child description authored.
"""

RECONSTRUCTION_LOOP_TYPE_NAME = "reconstruction"
"""The label carrying the same distinction for a reader that reads names."""


@dataclass(frozen=True)
class ReconstructionLoop:
    """One loop of a reconstruction's own table, as the entry carries it."""

    name: str
    radius: float
    height: float
    toroidal_span: float

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON representation."""

        return {
            "name": self.name,
            "radius": float(self.radius),
            "height": float(self.height),
            "toroidal_span": float(self.toroidal_span),
        }


def _is_reconstruction(loop: Any) -> bool:
    """Return whether one flux-loop entry belongs to the reconstruction table."""

    return int(loop.type.index) == RECONSTRUCTION_LOOP_TYPE


def write_reconstruction_loop_table(
    magnetics: Any,
    loops: Sequence[ReconstructionLoop],
) -> None:
    """Write a reconstruction loop table as further flux-loop entries.

    The table is kept as one trailing block so a second write replaces it rather
    than appending a duplicate, and the described loops are never touched: only
    entries already carrying the private type index are rewritten.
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

    flux_loop = magnetics.flux_loop
    held = [index for index, loop in enumerate(flux_loop) if _is_reconstruction(loop)]
    start = len(flux_loop) - len(held) if held else len(flux_loop)
    if held and held != list(range(start, len(flux_loop))):
        raise ValueError(
            "the reconstruction loop entries are not the trailing block of "
            "magnetics/flux_loop, so rewriting them would move a described loop"
        )
    if len(flux_loop) != start + len(rows):
        flux_loop.resize(start + len(rows))
    for offset, row in enumerate(rows):
        entry = flux_loop[start + offset]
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


def read_reconstruction_loop_table(
    magnetics: Any,
) -> tuple[ReconstructionLoop, ...] | None:
    """Return the reconstruction loop table one entry carries, or ``None``."""

    rows: list[ReconstructionLoop] = []
    for loop in magnetics.flux_loop:
        if not _is_reconstruction(loop):
            continue
        if len(loop.position) == 0:
            raise ValueError(
                f"reconstruction loop {str(loop.name)!r} carries no position, so it "
                "does not state where the loop is"
            )
        first = loop.position[0]
        last = loop.position[-1]
        rows.append(
            ReconstructionLoop(
                name=str(loop.name),
                radius=float(first.r),
                height=float(first.z),
                toroidal_span=float(last.phi) - float(first.phi),
            )
        )
    return tuple(rows) or None


@dataclass(frozen=True)
class CoilColumns:
    """The solve-input coil columns one entry carries, and what it cannot."""

    currents: Mapping[str, np.ndarray]
    absent: Mapping[str, str]
    unaccounted: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON representation, without the sample arrays."""

        return {
            "absent": {name: reason for name, reason in sorted(self.absent.items())},
            "columns": list(self.columns),
            "unaccounted": list(self.unaccounted),
            "written": sorted(self.currents),
        }

    @property
    def columns(self) -> tuple[str, ...]:
        """Return every column the entry states, written or absent."""

        return tuple(sorted({*self.currents, *self.absent}))


def read_solve_input_coil_columns(pf_active: Any) -> CoilColumns | None:
    """Return each coil's solve-input column as the source published it.

    A coil current written into the entry is the current in one conductor, which
    is what the dictionary defines that field to be.  A source that publishes a
    winding's feed current instead states that relation in provenance, and the
    factor is applied here so the value returned is the source's own column.  A
    column the source could not provide is returned absent with its reason; a coil
    that is neither written nor named is reported as unaccounted for, which is what
    separates a column the source has nothing for from one an authoring path
    silently dropped.
    """

    feed = read_coil_feed_relation(pf_active) or {}
    declared = read_absent_coil_columns(pf_active) or {}
    currents: dict[str, np.ndarray] = {}
    for coil in pf_active.coil:
        name = str(coil.name)
        data = np.asarray(coil.current.data, dtype=float)
        if data.size == 0:
            continue
        currents[name] = data * float(feed.get(name, 1.0))
    if not currents and not declared:
        return None
    contradictory = sorted({*currents} & {*declared})
    if contradictory:
        raise ValueError(
            f"coil columns {contradictory} are both written and declared absent on "
            "the same entry, so it does not state one answer for them"
        )
    accounted = {*currents, *declared}
    names = tuple(str(coil.name) for coil in pf_active.coil)
    unaccounted = tuple(name for name in names if name not in accounted)
    return CoilColumns(
        currents=currents,
        absent=dict(declared),
        unaccounted=unaccounted,
    )
