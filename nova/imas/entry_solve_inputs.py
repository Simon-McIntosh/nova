"""The corrected solve inputs a machine entry carries, read without a machine name.

A solve consumes one dense payload: a field clock, a current per described coil, a
signal and a unit per described sensor, the plasma current, one correction
statement per sensor, and where each group of values came from.  This module reads
that payload out of a served entry alone.  It names no machine, opens no archive
and carries no conversion, so a consumer that reads through it stops being a
machine reader.

The entry states the payload in the dictionary's own fields: ``pf_active`` coil
currents, ``magnetics`` probe fields and flux-loop fluxes, the plasma current, one
validity flag per sensor, and the record of which source channel reached which
node.  Two quantities the payload carries are optional, and the entry states
whether it has them:

- the ladder of candidate acquisition settings behind an applied correction has
  no dictionary field, so it is named as absent on every entry;
- a coil column the source could not provide is named beside its reason rather
  than written, so it appears in the returned ``absent`` tuple by name.

Nothing here substitutes a zero for a quantity the entry does not state.  A
required numeric quantity the entry lacks comes back as ``None`` and is named in
``absent``; a column that is absent stays out of the arrays.  A caller that reads
a value must consult the absent list first, which is what keeps a missing channel
from reading as a measured zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from nova.imas.entry_quantities import (
    TURN_UNCERTAINTY,
    EntrySource,
    interpolate_onto,
    read_acquisition_scales,
    read_channel_dispositions,
    read_channel_nodes,
    read_coil_feed_relation,
    read_coil_turns,
    read_source_provenance,
)
from nova.imas.reconstruction_loop import read_solve_input_coil_columns

ABSENT_CANDIDATE_SETTINGS = "correction-candidate-settings"
"""The acquisition ladder behind an applied correction, which no field carries."""

ABSENT_CHANNEL_IDENTITY = "sensor-source-channel-identity"
"""Which archive channel reached each sensor node, when the entry does not say."""

ABSENT_DISPOSITIONS = "sensor-channel-dispositions"
"""Every sensor's correction disposition, when the entry does not record them."""

ABSENT_PLASMA_CURRENT = "plasma-current"
"""The plasma current, when the entry carries no waveform for it."""

ABSENT_SOURCE_PROVENANCE = "source-provenance"
"""Where each group of values came from, when the entry does not record it."""

ABSENT_TURN_UNCERTAINTY = TURN_UNCERTAINTY
"""The turn-count interval of every conductor, when the entry carries none.

The name is the drive map's own, imported rather than restated, so a consumer
reconciling the two absent lists compares one quantity and not two spellings.
"""

ABSENT_DISPOSITION_PREFIX = "sensor-disposition:"
"""The prefix naming one sensor whose correction disposition the entry lacks."""

_PROBE_FIELD_SUFFIX = "/field"
"""The field node of a poloidal-field probe, whose samples are in tesla."""

_LOOP_FLUX_SUFFIX = "/flux"
"""The flux node of a flux loop, whose samples are in weber."""

_SENSOR_UNITS = (_PROBE_FIELD_SUFFIX, "T"), (_LOOP_FLUX_SUFFIX, "Wb")
"""The unit each sensor structure's samples are stated in."""


@dataclass(frozen=True)
class ChannelCorrection:
    """The acquisition setting divided out of one channel, and what warranted it."""

    channel: str
    shot: int
    scale: float
    disposition: str

    @property
    def applied(self) -> bool:
        """Return whether the read divided by this setting."""

        return self.disposition in ("measured", "bracketed")


@dataclass(frozen=True)
class EntrySolveInputs:
    """The corrected solve inputs one entry carries, and what it could not.

    ``time_s`` is the field clock and every array shares its first dimension, one
    row per slice.  ``plasma_current_a`` is ``None`` when the entry carries no
    plasma-current waveform, and a sensor or coil column the entry does not state
    is absent from the arrays and named in ``absent`` with its reason in
    ``absent_reasons``.
    """

    shot: int
    time_s: np.ndarray
    coil_channels: tuple[str, ...]
    coil_currents_a: np.ndarray
    sensor_channels: tuple[str, ...]
    sensor_signals: np.ndarray
    sensor_units: tuple[str, ...]
    plasma_current_a: np.ndarray | None
    corrections: tuple[ChannelCorrection, ...] = ()
    provenance: tuple[EntrySource, ...] = ()
    absent: tuple[str, ...] = ()
    absent_reasons: Mapping[str, str] = field(default_factory=dict)

    @property
    def slice_count(self) -> int:
        """Return the number of solve slices in the payload."""

        return int(self.time_s.size)

    @property
    def bytes_per_slice(self) -> int:
        """Return the dense numeric bytes one staged solve slice occupies."""

        if self.slice_count == 0:
            return 0
        total = (
            self.time_s.nbytes
            + self.coil_currents_a.nbytes
            + self.sensor_signals.nbytes
            + (0 if self.plasma_current_a is None else self.plasma_current_a.nbytes)
        )
        return int(total // self.slice_count)


def _unit_for(node_path: str) -> str:
    """Return the unit a sensor node's samples are stated in."""

    for suffix, unit in _SENSOR_UNITS:
        if node_path.endswith(suffix):
            return unit
    raise ValueError(
        f"sensor node {node_path!r} is neither a probe field nor a flux-loop flux, "
        "so the entry does not state what its samples mean"
    )


def _sensor_nodes(ids: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Return each sensor node and the IDS path that holds it, keyed by channel.

    The entry states the mapping when the authoring recorded it, and a recorded
    channel is read under the source name it carries.  Every sampled probe and
    flux loop the record does not reach is read under its own described name, so
    a partial record narrows the source identity of the channels it lost rather
    than dropping the channels themselves: the reader still returns their
    signals, and their missing disposition is named in ``absent``.
    """

    magnetics = ids["magnetics"]
    nodes: dict[str, Any] = {}
    paths: dict[str, str] = {}
    recorded = read_channel_nodes(magnetics) or {}
    for channel, path in recorded.items():
        node = _resolve_node(magnetics, path)
        if len(node.data) == 0:
            continue
        nodes[channel] = node
        paths[channel] = path
    covered = set(paths.values())
    for index, probe in enumerate(magnetics.b_field_pol_probe):
        if len(probe.field.data) == 0:
            continue
        path = f"magnetics/b_field_pol_probe({index})/field"
        if path in covered:
            continue
        nodes[str(probe.name)] = probe.field
        paths[str(probe.name)] = path
    for index, loop in enumerate(magnetics.flux_loop):
        if len(loop.flux.data) == 0:
            continue
        path = f"magnetics/flux_loop({index})/flux"
        if path in covered:
            continue
        nodes[str(loop.name)] = loop.flux
        paths[str(loop.name)] = path
    return nodes, paths


def _resolve_node(magnetics: Any, path: str) -> Any:
    """Return the IDS node one recorded path names."""

    structure, _, remainder = path.partition("(")
    index_text, _, suffix = remainder.partition(")")
    structure = structure.split("/", 1)[1]
    if not suffix.startswith("/") or not index_text.isdigit():
        raise ValueError(f"recorded sensor path {path!r} is not a probe or loop node")
    collection = getattr(magnetics, structure, None)
    if collection is None:
        raise ValueError(f"recorded sensor path {path!r} names no magnetics structure")
    return getattr(collection[int(index_text)], suffix.lstrip("/"))


def _field_clock(nodes: Mapping[str, Any]) -> np.ndarray:
    """Return the clock every sensor shares, refusing an entry that has none."""

    clocks: list[np.ndarray] = []
    for channel, node in nodes.items():
        clock = np.asarray(node.time, dtype=float)
        if clock.size == 0:
            continue
        clocks.append(clock)
    if not clocks:
        raise ValueError("the entry carries no sampled sensor, so it states no clock")
    clock = clocks[0]
    for other in clocks[1:]:
        if other.shape != clock.shape or not np.array_equal(other, clock):
            raise ValueError(
                "the entry's sensor channels do not share one field clock, so no "
                "single slice index maps them"
            )
    return clock


def _coil_columns(
    pf_active: Any,
    time: np.ndarray,
) -> tuple[tuple[str, ...], np.ndarray, dict[str, str]]:
    """Return each stated coil column on the field clock, and each absent one."""

    columns = read_solve_input_coil_columns(pf_active)
    if columns is None:
        return (), np.empty((time.size, 0)), {}
    if columns.unaccounted:
        raise ValueError(
            "the entry states no column and no absence for coils "
            f"{list(columns.unaccounted)}, so it does not say what a solve reads"
        )
    feed = read_coil_feed_relation(pf_active) or {}
    names = tuple(sorted(columns.currents))
    currents = []
    for name in names:
        coil = next(item for item in pf_active.coil if str(item.name) == name)
        measured = np.asarray(coil.current.data, dtype=float)
        measured_time = np.asarray(coil.current.time, dtype=float)
        if measured.shape == time.shape and np.array_equal(measured_time, time):
            column = measured
        else:
            column = interpolate_onto(time, measured_time, measured)
        currents.append(column * float(feed.get(name, 1.0)))
    block = np.column_stack(currents) if currents else np.empty((time.size, 0))
    return names, block, dict(columns.absent)


def _plasma_current(magnetics: Any, time: np.ndarray) -> np.ndarray | None:
    """Return the plasma current on the field clock, or ``None`` when unstated."""

    if len(magnetics.ip) == 0:
        return None
    node = magnetics.ip[0]
    values = np.asarray(node.data, dtype=float)
    if values.size == 0:
        return None
    clock = np.asarray(node.time, dtype=float)
    if values.shape == time.shape and np.array_equal(clock, time):
        return values
    return interpolate_onto(time, clock, values)


def _corrections(
    magnetics: Any,
    channels: Sequence[str],
    *,
    shot: int,
) -> tuple[tuple[ChannelCorrection, ...], tuple[str, ...]]:
    """Return each sensor's correction statement and each sensor that has none.

    A sensor the entry carries no disposition for is named in the second half
    rather than dropped, because a correction list missing one channel silently
    reads as a channel that needed no correction -- which is a different claim
    from one nobody recorded a disposition for.
    """

    dispositions = read_channel_dispositions(magnetics) or {}
    scales = read_acquisition_scales(magnetics) or {}
    sources = read_source_provenance(magnetics) or ()
    source_shot = sources[0].shot if sources else int(shot)
    corrections = tuple(
        ChannelCorrection(
            channel=channel,
            shot=int(source_shot),
            scale=float(scales.get(channel, 1.0)),
            disposition=str(dispositions[channel]),
        )
        for channel in channels
        if channel in dispositions
    )
    unrecorded = tuple(channel for channel in channels if channel not in dispositions)
    return corrections, unrecorded


def read_corrected_solve_inputs_from_entry(
    ids: Mapping[str, Any],
    *,
    shot: int,
) -> EntrySolveInputs:
    """Return the corrected solve inputs one served entry carries.

    ``ids`` holds the dynamic IDSs the authoring wrote, keyed by name.  The
    returned payload is the dense per-slice contract a solve consumes, read from
    the dictionary's own fields, and ``absent`` names every optional quantity the
    entry did not carry so a consumer states what it lacked rather than treating
    it as zero.
    """

    magnetics = ids["magnetics"]
    pf_active = ids["pf_active"]
    nodes, _paths = _sensor_nodes(dict(ids))
    time = _field_clock(nodes)
    channels = tuple(sorted(nodes))
    signals = (
        np.column_stack(
            [np.asarray(nodes[channel].data, dtype=float) for channel in channels]
        )
        if channels
        else np.empty((time.size, 0))
    )
    units = tuple(_unit_for(_paths[channel]) for channel in channels)
    absent: list[str] = []
    reasons: dict[str, str] = {}

    coil_channels, coil_currents, coil_absent = _coil_columns(pf_active, time)
    for name, reason in coil_absent.items():
        absent.append(name)
        reasons[name] = reason

    plasma = _plasma_current(magnetics, time)
    if plasma is None:
        absent.append(ABSENT_PLASMA_CURRENT)

    corrections, unrecorded = _corrections(magnetics, channels, shot=shot)
    if read_channel_dispositions(magnetics) is None:
        absent.append(ABSENT_DISPOSITIONS)
    else:
        absent.extend(ABSENT_DISPOSITION_PREFIX + channel for channel in unrecorded)
    if read_channel_nodes(magnetics) is None:
        absent.append(ABSENT_CHANNEL_IDENTITY)
    sources = read_source_provenance(magnetics)
    if sources is None:
        absent.append(ABSENT_SOURCE_PROVENANCE)
    turns = read_coil_turns(pf_active) or {}
    # A conductor with no turn count makes no interval claim at all, so only a
    # stated count without its interval is the absent quantity.
    if any(row.turns is not None and row.interval is None for row in turns.values()):
        absent.append(ABSENT_TURN_UNCERTAINTY)
    if channels:
        absent.append(ABSENT_CANDIDATE_SETTINGS)

    return EntrySolveInputs(
        shot=int(shot),
        time_s=time,
        coil_channels=coil_channels,
        coil_currents_a=coil_currents,
        sensor_channels=channels,
        sensor_signals=signals,
        sensor_units=units,
        plasma_current_a=plasma,
        corrections=corrections,
        provenance=tuple(sources or ()),
        absent=tuple(sorted(absent)),
        absent_reasons=reasons,
    )
