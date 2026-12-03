"""The quantities an entry carries only when its source measured them.

A machine description is geometry and a value per channel, and every one of those
is present or explicitly set to no value.  A few quantities are neither: they exist
on the entries whose source measured them, and on the rest they are simply not
there.  Three of them are what a solve needs beyond the values themselves.

- The interval a turn count is supported to sits in the error bounds beside the
  count, ``pf_active/coil(i)/element(k)/turns_with_sign_error_{upper,lower}``, as
  the difference from the value, which is the Data Dictionary's own convention for
  an error.
- A channel's disposition on the shot that filled it sits in the validity flag of
  the signal that carries it, ``magnetics/b_field_pol_probe(i)/field/validity`` and
  ``magnetics/flux_loop(i)/flux/validity``.  One flag is one integer per channel, so
  it carries the disposition as a validity statement: a channel measured, and a
  channel whose setting was bracketed between two measured settings, are both valid
  data and share the flag's ordinary code, while a refused setting and an
  unmeasured channel take the flag's own invalidity codes.
- The acquisition setting divided out of a channel, the exact disposition of every
  channel, and the store, shot and group a corrected value came from are statements
  about how the data were made, and the Data Dictionary's home for that is
  ``ids_provenance``.  Each is written as one reference on
  ``ids_properties/provenance`` whose ``name`` carries the record in the fixed form
  below.

The reference form is ``nova:entry-quantity:<kind>:<json>``.  ``<kind>`` selects the
record and the JSON object holds it; channel labels, settings and identities are
carried exactly as given, and a float survives the round trip bit for bit because
JSON writes and reads a double in its shortest exact form.  One node per record,
each naming the IDS it describes in ``path``.

A caller that needs to know whether a quantity was measured must not be able to
mistake its absence for a measurement of zero, so every reader here returns
``None`` when the entry carries nothing for it.  A quantity the Data Dictionary has
no field for — the ladder of candidate settings behind an applied correction — is
carried nowhere and read as absent; :func:`read_candidate_settings` names it so a
consumer can say which quantity it lacked rather than treating it as zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from imas.ids_defs import EMPTY_FLOAT, EMPTY_INT

from nova.imas.machine_evidence import Uncertainty

REFERENCE_PREFIX = "nova:entry-quantity:"
"""Every reference this module writes begins with this token."""

TURN_UNCERTAINTY = "pf_active coil element turns_with_sign_error_upper/lower"
"""The fitted turn interval, named by the field pair that carries it.

A turn count is part of the machine description, so an entry without one cannot
describe the machine any map can be built from.  The interval the cohort fitted
around the count is optional: most sources state a count and no uncertainty, and
an entry that omits it still publishes every weight.  Where it is omitted the
quantity is named absent rather than given a zero-width interval, so a consumer
can list what it lacked instead of reading an agreement nobody measured.

One name, shared by the entry reader and the drive map, because a quantity a
consumer must reconcile between the two is one quantity however many modules
state it.
"""

KIND_DISPOSITIONS = "dispositions"
KIND_ACQUISITION_SCALES = "acquisition-scales"
KIND_SOURCE = "source"
KIND_COIL_FEED = "coil-feed"
KIND_ABSENT_COLUMNS = "absent-coil-columns"

VALIDITY_VALID = 0
"""The Data Dictionary's code for valid data from automated processing."""

VALIDITY_REFUSED = -1
"""The Data Dictionary's code for data with a processing problem identified."""

VALIDITY_UNMEASURED = -2
"""The Data Dictionary's code for data that should not be used."""

DISPOSITION_VALIDITY = {
    "measured": VALIDITY_VALID,
    "bracketed": VALIDITY_VALID,
    "refused": VALIDITY_REFUSED,
    "unmeasured": VALIDITY_UNMEASURED,
}
"""How each correction disposition reaches a channel's validity flag.

Two of the four are validity statements and take the flag's own codes.  The other
two are validity-clean: a channel the acquisition measured and a channel whose
setting was bracketed between two measured settings are both valid, and which of
them it was is carried in the disposition record rather than inferred here.
"""

_VALIDITY_DISPOSITIONS = {
    VALIDITY_REFUSED: "refused",
    VALIDITY_UNMEASURED: "unmeasured",
}
"""The dispositions a non-zero flag names exactly."""


@dataclass(frozen=True)
class EntrySource:
    """Where one group of corrected values came from, exactly enough to fetch it."""

    group: str
    group_identity: str
    shot: int
    store: str
    channels: tuple[str, ...]

    def as_record(self) -> dict[str, Any]:
        """Return the JSON-ready form."""

        return {
            "channels": list(self.channels),
            "group": self.group,
            "group_identity": self.group_identity,
            "shot": int(self.shot),
            "store": str(self.store),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> EntrySource:
        """Build one from a decoded record."""

        return cls(
            group=str(record["group"]),
            group_identity=str(record["group_identity"]),
            shot=int(record["shot"]),
            store=str(record["store"]),
            channels=tuple(str(name) for name in record["channels"]),
        )


def _absent_float(value: float) -> bool:
    """Return whether a float node carries no value."""

    return float(value) == float(EMPTY_FLOAT)


def _absent_int(value: int) -> bool:
    """Return whether an integer node carries no value."""

    return int(value) == int(EMPTY_INT)


def disposition_validity(disposition: str) -> int:
    """Return the validity flag one correction disposition takes."""

    try:
        return DISPOSITION_VALIDITY[disposition]
    except KeyError:
        raise ValueError(
            f"no validity flag for correction disposition {disposition!r}; "
            f"known dispositions are {sorted(DISPOSITION_VALIDITY)}"
        ) from None


def validity_disposition(validity: int) -> str | None:
    """Return the disposition a validity flag names, or ``None`` for valid data.

    A valid channel's exact disposition is not a validity statement, so a flag of
    zero does not name one; :func:`read_channel_dispositions` carries the exact
    word for every channel the entry records.
    """

    return _VALIDITY_DISPOSITIONS.get(int(validity))


def write_turn_uncertainty(
    element: Any,
    *,
    value: Any,
    uncertainty: Uncertainty | None,
) -> None:
    """Write one coil element's turn count and the interval it is supported to.

    ``uncertainty`` is the closed interval the true count lies in, so the error
    bounds written beside the value are its distance from the value in each
    direction.  An element whose source measured a count but no interval keeps the
    count and carries no bounds, and one whose source measured neither keeps
    neither: a zero-width interval would assert an agreement that was never
    measured.
    """

    element.turns_with_sign = float(value)
    if uncertainty is None:
        return
    element.turns_with_sign_error_upper = float(uncertainty.upper - float(value))
    element.turns_with_sign_error_lower = float(float(value) - uncertainty.lower)


def read_turn_uncertainty(element: Any) -> Uncertainty | None:
    """Return one coil element's turn-count interval, or ``None`` when absent."""

    value = float(element.turns_with_sign)
    upper = float(element.turns_with_sign_error_upper)
    lower = float(element.turns_with_sign_error_lower)
    if any(_absent_float(node) for node in (value, upper, lower)):
        return None
    return Uncertainty(lower=value - lower, upper=value + upper, unit="turn")


@dataclass(frozen=True)
class CoilTurns:
    """One conductor's signed turn count and the interval it is supported to.

    The count is ``None`` where the entry carries the dictionary's empty value,
    because a conductor whose count no source fixed has no conductor current to
    serve, and that interval-free statement is different from a count of zero.
    """

    turns: float | None
    interval: Uncertainty | None

    def validate(self) -> None:
        """Reject an interval that does not contain its own count."""

        if self.turns is None:
            if self.interval is not None:
                raise ValueError("a turn count that is absent cannot carry an interval")
            return
        if self.interval is not None and not (
            self.interval.lower <= self.turns <= self.interval.upper
        ):
            raise ValueError(
                f"turn interval [{self.interval.lower}, {self.interval.upper}] does "
                f"not contain its own count {self.turns}"
            )


def read_coil_turns(pf_active: Any) -> dict[str, CoilTurns] | None:
    """Return each conductor's signed turn count and interval from one entry.

    A coil's elements state one count, so an entry whose elements disagree cannot
    say what its own turn count is and is refused rather than resolved by
    choosing one.  A coil whose elements carry the dictionary's empty value has no
    count, and returns ``None`` for it.
    """

    rows: dict[str, CoilTurns] = {}
    for coil in pf_active.coil:
        name = str(coil.name)
        values = {float(element.turns_with_sign) for element in coil.element}
        present = {value for value in values if not _absent_float(value)}
        if len(present) > 1:
            raise ValueError(
                f"coil {name!r} carries {len(present)} different turn counts across "
                "its elements, so it does not state one"
            )
        turns = next(iter(present)) if present else None
        intervals = {
            interval
            for element in coil.element
            if (interval := read_turn_uncertainty(element)) is not None
        }
        if len(intervals) > 1:
            raise ValueError(
                f"coil {name!r} carries {len(intervals)} different turn intervals "
                "across its elements, so it does not state one"
            )
        row = CoilTurns(
            turns=turns,
            interval=next(iter(intervals)) if intervals else None,
        )
        row.validate()
        rows[name] = row
    return rows or None


def read_turn_uncertainties(pf_active: Any) -> dict[str, Uncertainty] | None:
    """Return every conductor's turn-count interval, or ``None`` when absent.

    The count is one statement about a conductor, so a coil's elements carry the
    same interval; a coil whose elements disagree is an entry that cannot say what
    its own interval is, and that is reported rather than resolved by picking one.

    Intervals are compared by value: each element read builds its own
    :class:`Uncertainty`, so an interval two elements agree on is two equal
    objects, and identity would report that agreement as a disagreement.
    """

    intervals: dict[str, Uncertainty] = {}
    for coil in pf_active.coil:
        name = str(coil.name)
        found = {
            interval
            for element in coil.element
            if (interval := read_turn_uncertainty(element)) is not None
        }
        if not found:
            continue
        if len(found) > 1:
            raise ValueError(
                f"coil {name!r} carries {len(found)} different turn intervals across "
                "its elements, so it does not state one"
            )
        intervals[name] = next(iter(found))
    return intervals or None


def write_channel_validity(signal: Any, disposition: str) -> None:
    """Write one channel's disposition into the validity flag of its signal node."""

    signal.validity = disposition_validity(disposition)


def read_channel_validity(signal: Any) -> int | None:
    """Return one signal node's validity flag, or ``None`` when it was not set."""

    validity = int(signal.validity)
    return None if _absent_int(validity) else validity


def _append_reference(ids: Any, path: str, kind: str, body: Mapping[str, Any]) -> None:
    """Append one encoded quantity as a provenance reference.

    Growing the node array resets every row it already held to no value, so the
    rows are preserved across the growth: a node already there is another writer's
    record and is left exactly as it was found.
    """

    provenance = ids.ids_properties.provenance
    existing = [
        (
            str(node.path),
            [
                (str(reference.name), str(reference.timestamp))
                for reference in node.reference
            ],
        )
        for node in provenance.node
    ]
    provenance.node.resize(len(existing) + 1)
    for index, (node_path, references) in enumerate(existing):
        held = provenance.node[index]
        held.path = node_path
        held.reference.resize(len(references))
        for offset, (name, timestamp) in enumerate(references):
            held.reference[offset].name = name
            held.reference[offset].timestamp = timestamp
    node = provenance.node[len(existing)]
    node.path = path
    node.reference.resize(1)
    node.reference[0].name = (
        REFERENCE_PREFIX
        + kind
        + ":"
        + json.dumps(body, separators=(",", ":"), sort_keys=True)
    )


def _decode_references(ids: Any) -> list[Mapping[str, Any]]:
    """Return every record this module wrote on one IDS, in node order."""

    records: list[Mapping[str, Any]] = []
    for node in ids.ids_properties.provenance.node:
        for reference in node.reference:
            name = str(reference.name)
            if not name.startswith(REFERENCE_PREFIX):
                continue
            payload = name[len(REFERENCE_PREFIX) :]
            kind, _, body = payload.partition(":")
            try:
                record = json.loads(body)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"provenance reference {name!r} is not a readable {kind!r} record"
                ) from error
            record = dict(record)
            record["kind"] = kind
            records.append(record)
    return records


def _records_of_kind(ids: Any, kind: str) -> list[Mapping[str, Any]]:
    return [record for record in _decode_references(ids) if record.get("kind") == kind]


def write_dispositions(
    ids: Any,
    *,
    path: str,
    dispositions: Mapping[str, str],
    nodes: Mapping[str, str] | None = None,
) -> None:
    """Record every sensor channel's disposition, keyed by its archive channel.

    ``nodes`` names the IDS node each channel reached, so a reader that knows only
    the entry can recover which described sensor a source channel filled.  It is
    a statement about the data and rides beside the disposition it belongs to.
    """

    body: dict[str, Any] = {
        "dispositions": {str(k): str(v) for k, v in sorted(dispositions.items())}
    }
    if nodes:
        body["nodes"] = {str(k): str(v) for k, v in sorted(nodes.items())}
    _append_reference(ids, path, KIND_DISPOSITIONS, body)


def write_acquisition_scales(
    ids: Any,
    *,
    path: str,
    scales: Mapping[str, float],
) -> None:
    """Record every acquisition setting divided out of a channel."""

    _append_reference(
        ids,
        path,
        KIND_ACQUISITION_SCALES,
        {"scales": {str(k): float(v) for k, v in sorted(scales.items())}},
    )


def write_sources(ids: Any, *, path: str, sources: Sequence[EntrySource]) -> None:
    """Record where each group of corrected values came from."""

    for source in sources:
        _append_reference(ids, path, KIND_SOURCE, source.as_record())


def read_channel_dispositions(ids: Any) -> dict[str, str] | None:
    """Return every recorded sensor channel's disposition, or ``None`` when absent."""

    merged: dict[str, str] = {}
    for record in _records_of_kind(ids, KIND_DISPOSITIONS):
        merged.update({str(k): str(v) for k, v in record["dispositions"].items()})
    return merged or None


def read_channel_nodes(ids: Any) -> dict[str, str] | None:
    """Return the IDS node each recorded sensor channel reached, or ``None``."""

    merged: dict[str, str] = {}
    for record in _records_of_kind(ids, KIND_DISPOSITIONS):
        merged.update({str(k): str(v) for k, v in record.get("nodes", {}).items()})
    return merged or None


def read_acquisition_scales(ids: Any) -> dict[str, float] | None:
    """Return every applied acquisition setting, or ``None`` when absent."""

    merged: dict[str, float] = {}
    for record in _records_of_kind(ids, KIND_ACQUISITION_SCALES):
        merged.update({str(k): float(v) for k, v in record["scales"].items()})
    return merged or None


def read_source_provenance(ids: Any) -> tuple[EntrySource, ...] | None:
    """Return where each group of corrected values came from, when recorded."""

    sources = tuple(
        EntrySource.from_record(record) for record in _records_of_kind(ids, KIND_SOURCE)
    )
    return sources or None


def write_coil_feed_relation(
    ids: Any,
    *,
    path: str,
    factors: Mapping[str, float],
) -> None:
    """Record how far each conductor's current sits from the source's column.

    The dictionary's coil current is the current in one conductor.  A winding fed
    as several parallel circuits carries a fraction of the feed in each, so the
    source's published column is the conductor current scaled by the number of
    circuits.  Recording that factor beside the values is what lets a reader
    recover the source's own column without re-deriving the split, and an entry
    that carries no relation states the two are equal.
    """

    if not factors:
        return
    _append_reference(
        ids,
        path,
        KIND_COIL_FEED,
        {"factors": {str(k): float(v) for k, v in sorted(factors.items())}},
    )


def read_coil_feed_relation(ids: Any) -> dict[str, float] | None:
    """Return every recorded feed factor, or ``None`` when the entry carries none."""

    merged: dict[str, float] = {}
    for record in _records_of_kind(ids, KIND_COIL_FEED):
        merged.update({str(k): float(v) for k, v in record["factors"].items()})
    return merged or None


def write_absent_coil_columns(
    ids: Any,
    *,
    path: str,
    columns: Mapping[str, str],
) -> None:
    """Record every coil column the source could not provide, with its reason."""

    if not columns:
        return
    _append_reference(
        ids,
        path,
        KIND_ABSENT_COLUMNS,
        {"columns": {str(k): str(v) for k, v in sorted(columns.items())}},
    )


def read_absent_coil_columns(ids: Any) -> dict[str, str] | None:
    """Return every coil column recorded as absent, or ``None`` when none is."""

    merged: dict[str, str] = {}
    for record in _records_of_kind(ids, KIND_ABSENT_COLUMNS):
        merged.update({str(k): str(v) for k, v in record["columns"].items()})
    return merged or None


def interpolate_onto(
    time: np.ndarray,
    source_time: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Put one channel's samples on another clock by linear interpolation.

    Excitation and response are routinely acquired on different clocks, so a
    coil current or a plasma current is read at the field sample times.  A
    sample outside the channel's own recorded span is marked with a not-a-number
    rather than holding the end value, because a flat hold would assert a
    measurement that was never recorded.  This is the arithmetic the archive
    read performs, so a value read back from an entry reproduces the value the
    archive reader served.
    """

    finite = np.isfinite(source_time) & np.isfinite(values)
    if int(np.count_nonzero(finite)) < 2:
        return np.full(time.shape, np.nan)
    order = np.argsort(source_time[finite], kind="stable")
    source = source_time[finite][order]
    samples = values[finite][order]
    result = np.interp(time, source, samples, left=np.nan, right=np.nan)
    return np.where((time >= source[0]) & (time <= source[-1]), result, np.nan)


def read_candidate_settings(ids: Any) -> None:
    """Return the candidate settings behind a correction, which no field carries.

    The intermediate ladder values a reader weighed before promoting one setting are
    a property of the read, not of the data, and the Data Dictionary holds them
    nowhere.  The reader returns nothing for them on every entry rather than a zero,
    so a consumer lists this as a quantity its source could not carry.
    """

    return None
