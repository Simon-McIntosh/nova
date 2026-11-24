"""The joint acceptance for one forward-solve row, as one predicate.

An acceptance row is admitted only when every clause that applies to its kind
holds.  Each clause keeps its own verdict, so an aggregate pass can never hide
which clause moved: a solve can reach a 1e-12 global residual on a state whose
flux map and boundary level are wrong, and one such row did.

Applicability comes from the row's *kind*, never from which clauses a caller
happened to supply.  A clause that applies to the kind and is supplied without a
measurement is reported ``not_measured``, and a row carrying any unmeasured
applicable clause is ``incomplete`` rather than admitted.  Absence of a
measurement is therefore never read as a pass, and a row cannot be admitted by
declaring fewer clauses.

Clause families, one for each row of the acceptance table: the global
residual, the constraint rows at their declared scales, the axis and admitted
X-point positions, the map's fidelity at the analytic state (analytic rows only,
where the exterior is posed on the exact support), support stability and the
boundary class (rows that declare them, such as an air-core row), and the
compile-cost and tracing clauses taken as recorded inputs from the lane.

Two exclusions are structural.  The map-fidelity clause is not judged on a
centroid-constrained or frame row: the coarse centroid rungs cannot meet the
1e-2 relative-sup bound, so they are excluded from it and a value supplied on
such a row is recorded without being judged.  Support stability and the
boundary class are judged only where the row declares them.

``NOVA_JOINT_ACCEPTANCE_RESIDUAL_ONLY`` reduces the predicate to the global
residual alone.  It exists so a test can show that the residual-only reading
admits a state the joint predicate refuses; it is not a production switch.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "AIR_CORE",
    "ANALYTIC",
    "ATTRIBUTES",
    "BOUNDARY_CLASS",
    "CENTROID",
    "COMPILE_COST",
    "CONSTRAINT_ROW",
    "Clause",
    "ClauseVerdict",
    "EQUALITY",
    "FRAME",
    "GLOBAL_RESIDUAL",
    "KINDS",
    "LOWER",
    "MAGNITUDE",
    "MAP_FIDELITY",
    "NULL_BOUND_PITCHES",
    "NULL_POSITION",
    "RESIDUAL_ONLY_ENV",
    "RowAcceptance",
    "SUPPORT_STABILITY",
    "TRACING",
    "UPPER",
    "evaluate",
]

GLOBAL_RESIDUAL = "global_residual"
CONSTRAINT_ROW = "constraint_row"
NULL_POSITION = "null_position"
MAP_FIDELITY = "map_fidelity"
SUPPORT_STABILITY = "support_stability"
BOUNDARY_CLASS = "boundary_class"
COMPILE_COST = "compile_cost"
TRACING = "tracing"
ATTRIBUTES = "attributes"

UPPER = "upper"
MAGNITUDE = "magnitude"
LOWER = "lower"
EQUALITY = "equality"

ANALYTIC = "analytic"
CENTROID = "centroid"
FRAME = "frame"
AIR_CORE = "air_core"
KINDS = (ANALYTIC, CENTROID, FRAME, AIR_CORE)

PASS = "pass"
FAIL = "fail"
NOT_APPLICABLE = "not_applicable"
NOT_MEASURED = "not_measured"

ADMITTED = "admitted"
REFUSED = "refused"
INCOMPLETE = "incomplete"

RESIDUAL_ONLY_ENV = "NOVA_JOINT_ACCEPTANCE_RESIDUAL_ONLY"

# The null-position bound is fixed by the acceptance: the axis and every
# admitted X-point sit within one pitch.  A row may declare a tighter scale
# (the centroid certificate asks a tenth of a pitch) but never a looser one.
NULL_BOUND_PITCHES = 1.0

# Families judged for each row kind.  The map-fidelity clause is absent from
# every kind but the analytic one, and support stability and the boundary class
# are judged only on a row that declares them.
_REQUIRED: dict[str, tuple[str, ...]] = {
    ANALYTIC: (
        GLOBAL_RESIDUAL,
        CONSTRAINT_ROW,
        NULL_POSITION,
        MAP_FIDELITY,
        COMPILE_COST,
        TRACING,
    ),
    CENTROID: (
        GLOBAL_RESIDUAL,
        CONSTRAINT_ROW,
        NULL_POSITION,
        COMPILE_COST,
        TRACING,
    ),
    FRAME: (
        GLOBAL_RESIDUAL,
        CONSTRAINT_ROW,
        NULL_POSITION,
        COMPILE_COST,
        TRACING,
    ),
    AIR_CORE: (
        GLOBAL_RESIDUAL,
        CONSTRAINT_ROW,
        NULL_POSITION,
        SUPPORT_STABILITY,
        BOUNDARY_CLASS,
        COMPILE_COST,
        TRACING,
    ),
}

# Families that are recorded but never judged for a kind.  A supplied value is
# kept on the verdict so a receipt can report it beside the verdict that
# excluded it.
_EXCLUDED: dict[str, tuple[str, ...]] = {
    ANALYTIC: (SUPPORT_STABILITY, BOUNDARY_CLASS),
    CENTROID: (MAP_FIDELITY, SUPPORT_STABILITY, BOUNDARY_CLASS),
    FRAME: (MAP_FIDELITY, SUPPORT_STABILITY, BOUNDARY_CLASS),
    AIR_CORE: (MAP_FIDELITY,),
}

_FAMILY_ORDER = (
    GLOBAL_RESIDUAL,
    CONSTRAINT_ROW,
    NULL_POSITION,
    MAP_FIDELITY,
    SUPPORT_STABILITY,
    BOUNDARY_CLASS,
    COMPILE_COST,
    TRACING,
    ATTRIBUTES,
)


@dataclass(frozen=True)
class Clause:
    """One acceptance clause and the scale it is declared at.

    ``key`` is unique within the row and names the clause in a refusal, for
    example ``constraint_row.boundary_level``.  ``measured`` is the value the
    row achieved at ``scale``; ``bound`` is the declared bound for that scale.
    A clause whose ``bound`` is ``None`` can be recorded but not judged.
    """

    key: str
    family: str
    measured: float | str | None
    bound: float | None
    comparison: str = UPPER
    scale: str = ""
    detail: str = ""

    def __post_init__(self) -> None:
        if self.family not in _FAMILY_ORDER:
            raise ValueError(f"unknown clause family {self.family!r}")
        if self.comparison not in (UPPER, MAGNITUDE, LOWER, EQUALITY):
            raise ValueError(f"unknown comparison {self.comparison!r}")


@dataclass(frozen=True)
class ClauseVerdict:
    """One clause's verdict, carrying the value and bound that produced it."""

    key: str
    family: str
    state: str
    measured: float | str | None
    bound: float | None
    scale: str = ""
    detail: str = ""

    def as_receipt(self) -> dict[str, object]:
        """Return this verdict in the shape a solve receipt stores."""

        return {
            "clause": self.key,
            "family": self.family,
            "state": self.state,
            "measured": self.measured,
            "bound": self.bound,
            "scale": self.scale,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RowAcceptance:
    """The joint verdict for one acceptance row.

    ``state`` is ``refused`` when any applicable clause fails, ``incomplete``
    when none fails but an applicable clause carries no measurement, and
    ``admitted`` only when every applicable clause passes.
    """

    row: str
    kind: str
    verdicts: tuple[ClauseVerdict, ...]

    @property
    def failing_clauses(self) -> tuple[str, ...]:
        return tuple(verdict.key for verdict in self.verdicts if verdict.state == FAIL)

    @property
    def unmeasured_clauses(self) -> tuple[str, ...]:
        return tuple(
            verdict.key for verdict in self.verdicts if verdict.state == NOT_MEASURED
        )

    @property
    def state(self) -> str:
        if self.failing_clauses:
            return REFUSED
        if self.unmeasured_clauses:
            return INCOMPLETE
        return ADMITTED

    @property
    def admitted(self) -> bool:
        return self.state == ADMITTED

    @property
    def refused(self) -> bool:
        return self.state == REFUSED

    def verdict(self, key: str) -> ClauseVerdict:
        """Return the verdict for ``key``, raising when the clause is absent."""

        for verdict in self.verdicts:
            if verdict.key == key:
                return verdict
        raise KeyError(key)

    def as_receipt(self) -> dict[str, object]:
        """Return the row's per-clause verdicts in the shape a receipt stores."""

        return {
            "row": self.row,
            "kind": self.kind,
            "state": self.state,
            "failing_clauses": list(self.failing_clauses),
            "unmeasured_clauses": list(self.unmeasured_clauses),
            "clauses": [verdict.as_receipt() for verdict in self.verdicts],
        }


def _validate_clauses(clauses: Sequence[Clause]) -> None:
    seen: set[str] = set()
    for clause in clauses:
        if clause.key in seen:
            raise ValueError(f"duplicate clause key {clause.key!r}")
        seen.add(clause.key)


def _judge(clause: Clause, ceiling: float | None = None) -> tuple[str, float | None]:
    """Return the clause's state and the bound it was judged against."""

    if clause.measured is None or clause.bound is None:
        return NOT_MEASURED, clause.bound
    measured = clause.measured
    bound = clause.bound if ceiling is None else min(clause.bound, ceiling)
    if clause.comparison == EQUALITY:
        return (PASS if measured == bound else FAIL), bound
    if isinstance(measured, str):
        return FAIL, bound
    if clause.comparison == LOWER:
        return (PASS if measured >= bound else FAIL), bound
    if clause.comparison == MAGNITUDE:
        return (PASS if abs(measured) <= bound else FAIL), bound
    return (PASS if measured <= bound else FAIL), bound


def _verdict(
    clause: Clause,
    state: str,
    detail: str = "",
    judged_bound: float | None = None,
) -> ClauseVerdict:
    return ClauseVerdict(
        key=clause.key,
        family=clause.family,
        state=state,
        measured=clause.measured,
        bound=clause.bound if judged_bound is None else judged_bound,
        scale=clause.scale,
        detail=detail or clause.detail,
    )


def _residual_only() -> bool:
    return os.environ.get(RESIDUAL_ONLY_ENV, "") not in ("", "0")


def evaluate(
    row: str,
    kind: str,
    clauses: Sequence[Clause],
) -> RowAcceptance:
    """Evaluate every clause that applies to ``row`` and return per-clause verdicts.

    ``kind`` fixes which families apply, so a caller cannot admit a row by
    leaving one out.  A required family with no declared clause reports one
    ``not_measured`` verdict for that family; a declared clause that this kind
    does not judge reports ``not_applicable`` and keeps its recorded value.
    """

    if kind not in KINDS:
        raise ValueError(f"unknown acceptance row kind {kind!r}")
    _validate_clauses(clauses)

    by_family: dict[str, list[Clause]] = {family: [] for family in _FAMILY_ORDER}
    for clause in clauses:
        by_family[clause.family].append(clause)

    required = _REQUIRED[kind]
    excluded = _EXCLUDED[kind]
    residual_only = _residual_only()

    verdicts: list[ClauseVerdict] = []
    for family in _FAMILY_ORDER:
        declared = by_family[family]
        if family in excluded:
            for clause in declared:
                verdicts.append(
                    _verdict(
                        clause,
                        NOT_APPLICABLE,
                        clause.detail
                        or f"the {family} clause is not judged on a {kind} row",
                    )
                )
            continue
        if family not in required:
            for clause in declared:
                verdicts.append(
                    _verdict(clause, NOT_APPLICABLE, "family not judged on this kind")
                )
            continue
        if not declared:
            verdicts.append(
                ClauseVerdict(
                    key=family,
                    family=family,
                    state=NOT_MEASURED,
                    measured=None,
                    bound=None,
                    detail=f"no {family} clause is declared for this {kind} row",
                )
            )
            continue
        if family == NULL_POSITION and not any(
            clause.key.endswith("axis") for clause in declared
        ):
            verdicts.append(
                ClauseVerdict(
                    key=f"{family}.axis",
                    family=family,
                    state=NOT_MEASURED,
                    measured=None,
                    bound=None,
                    detail="the axis position clause is not declared",
                )
            )
            continue
        for clause in declared:
            if residual_only and clause.family != GLOBAL_RESIDUAL:
                verdicts.append(
                    _verdict(
                        clause,
                        NOT_APPLICABLE,
                        "residual-only mutation: every clause but the global "
                        "residual is skipped",
                    )
                )
                continue
            ceiling = NULL_BOUND_PITCHES if family == NULL_POSITION else None
            state, judged_bound = _judge(clause, ceiling)
            verdicts.append(_verdict(clause, state, judged_bound=judged_bound))

    return RowAcceptance(row=row, kind=kind, verdicts=tuple(verdicts))
