"""The joint acceptance refuses a row that only the residual would admit.

The strong-rotation-compact-static 1000-cell row is the case the acceptance
exists for: its solve reaches a 1.6e-15 global residual and a 2.1e-16 scaled
constraint-row residual, and the state it reaches still sits 2.7e-2 of its flux
span off the analytic boundary level.  The receipt retained under
``docs/figures/centroid-constrained-oracle-solve/certificate-ladder-500-1000-probe``
is the record of that state, so this test reads the measured clauses from it
rather than restating them.  Its own values are asserted before the verdict, so
a corrupted or relocated receipt fails here instead of quietly passing.

The negative control is applied by the refusal test itself: with
``NOVA_JOINT_ACCEPTANCE_CONTROL`` set, that test reduces the predicate's required
families to the global residual alone, the state is admitted, and the test fails
by id.  The production module has no residual-only path; the control mutates its
own applicability tables from the test.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from nova.equilibrium import joint_acceptance
from nova.equilibrium.joint_acceptance import (
    AIR_CORE,
    ANALYTIC,
    BOUNDARY_CLASS,
    CENTROID,
    COMPILE_COST,
    CONSTRAINT_ROW,
    EQUALITY,
    GLOBAL_RESIDUAL,
    MAGNITUDE,
    MAP_FIDELITY,
    KINDS,
    NULL_POSITION,
    SUPPORT_STABILITY,
    TRACING,
    Clause,
    evaluate,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = (
    ROOT
    / "docs/figures/centroid-constrained-oracle-solve"
    / "certificate-ladder-500-1000-probe/strong-rotation-compact-static-1000.json"
)

EXECUTABLE_LIMIT_BYTES = 50_000_000
HOST_MEMORY_LIMIT_BYTES = 64_000_000_000
PITCH = "pitches of the analytic axis position"
SPAN = "fraction of the analytic flux span"
BYTES = "bytes"
# The negative control's flag.  It is read only by the refusal test, and only to
# reduce the predicate's required families to the global residual; nothing in
# nova.equilibrium reads it.
_CONTROL_ENV = "NOVA_JOINT_ACCEPTANCE_CONTROL"


def _residual_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reduce the required families to the global residual, as the control asks."""

    if os.environ.get(_CONTROL_ENV, "") in ("", "0"):
        return
    monkeypatch.setattr(
        joint_acceptance, "_REQUIRED", dict.fromkeys(KINDS, (GLOBAL_RESIDUAL,))
    )


def _clause_values() -> dict[str, object]:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))["clauses"]


def _receipt() -> dict[str, object]:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def _recorded_clauses(record: dict[str, object]) -> tuple[Clause, ...]:
    """The clause set the strong-1000 row declares, read from its own record.

    The level row's achieved boundary offset is judged at the span-relative
    global bound the certificate declares for it.  The map difference is
    recorded but not judged: the row is centroid-constrained, and the coarse
    centroid rungs are excluded from the map-fidelity bound.

    The lane clauses are the legacy route's own compile record.  The largest
    program it compiled is judged against the executable-size bound; the
    aggregate compile-call count is not a per-call-site count, the compile is a
    cold one and so carries no wall bound, and the solve predates the tracing
    clause, so each of those is declared without a measurement rather than
    silently omitted.
    """

    clauses = record["clauses"]
    tolerances = [float(value) for value in clauses["row_tolerance_pitches"]]
    return (
        Clause(
            key=GLOBAL_RESIDUAL,
            family=GLOBAL_RESIDUAL,
            measured=float(clauses["terminal_global_residual"]),
            bound=float(clauses["residual_limit"]),
            scale="absolute residual",
        ),
        Clause(
            key=f"{CONSTRAINT_ROW}.centroid",
            family=CONSTRAINT_ROW,
            measured=float(clauses["row_residual_sup"]),
            bound=min(tolerances),
            comparison=MAGNITUDE,
            scale=PITCH,
            detail=(
                "sup over the centroid rows against the tighter of their "
                f"declared tolerances {tolerances}"
            ),
        ),
        Clause(
            key=f"{CONSTRAINT_ROW}.boundary_level",
            family=CONSTRAINT_ROW,
            measured=float(clauses["net_boundary_level_over_span"]),
            bound=float(clauses["boundary_limit_over_span"]),
            comparison=MAGNITUDE,
            scale=SPAN,
            detail="achieved boundary flux level, gauge-free and compensator-removed",
        ),
        Clause(
            key=f"{NULL_POSITION}.axis",
            family=NULL_POSITION,
            measured=float(clauses["axis_error_pitches"]),
            bound=float(clauses["axis_limit_pitches"]),
            scale=PITCH,
            detail="the row admits no X-point, so the axis is its only null",
        ),
        Clause(
            key=MAP_FIDELITY,
            family=MAP_FIDELITY,
            measured=float(clauses["max_difference_over_span"]),
            bound=float(clauses["max_difference_limit"]),
            scale=SPAN,
            detail="recorded from the solved state; not judged on a centroid row",
        ),
        Clause(
            key=f"{COMPILE_COST}.programs_per_shape",
            family=COMPILE_COST,
            measured=None,
            bound=1.0,
            scale="programs per call site",
            detail=(
                "the legacy route records aggregate compile calls "
                f"({record['compile_calls']}), not programs per call site"
            ),
        ),
        Clause(
            key=f"{COMPILE_COST}.executable_size",
            family=COMPILE_COST,
            measured=float(record["compiled_program_size_bytes"]),
            bound=float(EXECUTABLE_LIMIT_BYTES),
            scale=BYTES,
            detail="largest compiled program on the legacy route",
        ),
        Clause(
            key=f"{COMPILE_COST}.compile_wall",
            family=COMPILE_COST,
            measured=None,
            bound=None,
            scale="seconds",
            detail=(
                "cold compile of the legacy route; the wall bound is for a "
                "program served from the pre-warm cache"
            ),
        ),
        Clause(
            key=f"{COMPILE_COST}.host_memory",
            family=COMPILE_COST,
            measured=float(record["peak_host_rss_kib"]) * 1024.0,
            bound=float(HOST_MEMORY_LIMIT_BYTES),
            scale=BYTES,
        ),
        Clause(
            key=f"{TRACING}.jit_and_vmap",
            family=TRACING,
            measured=None,
            bound=None,
            scale="traced under jax.jit and jax.vmap",
            detail="the legacy route's solve does not record its tracing",
        ),
    )


def _passing_lane_clauses() -> tuple[Clause, ...]:
    """Lane clauses that all hold, for the controls that isolate a state clause."""

    return (
        Clause(f"{COMPILE_COST}.programs_per_shape", COMPILE_COST, 1.0, 1.0),
        Clause(
            f"{COMPILE_COST}.executable_size",
            COMPILE_COST,
            4.0e7,
            float(EXECUTABLE_LIMIT_BYTES),
        ),
        Clause(f"{COMPILE_COST}.compile_wall", COMPILE_COST, 12.0, 60.0),
        Clause(
            f"{COMPILE_COST}.host_memory",
            COMPILE_COST,
            3.0e10,
            float(HOST_MEMORY_LIMIT_BYTES),
        ),
        Clause(f"{TRACING}.jit_and_vmap", TRACING, 1.0, 1.0),
    )


def _centroid_row(boundary_measured: float, *, executable: float = 4.0e7):
    """An otherwise-admitted centroid row whose boundary clause is set here."""

    return (
        Clause(GLOBAL_RESIDUAL, GLOBAL_RESIDUAL, 1.0e-14, 1.0e-12),
        Clause(
            f"{CONSTRAINT_ROW}.centroid",
            CONSTRAINT_ROW,
            1.0e-15,
            1.9e-4,
            comparison=MAGNITUDE,
        ),
        Clause(
            f"{CONSTRAINT_ROW}.boundary_level",
            CONSTRAINT_ROW,
            boundary_measured,
            1.0e-3,
            comparison=MAGNITUDE,
        ),
        Clause(f"{NULL_POSITION}.axis", NULL_POSITION, 0.021, 0.1),
        *_lane_clauses(executable),
    )


def _lane_clauses(executable: float = 4.0e7) -> tuple[Clause, ...]:
    """Passing lane clauses, with the executable size as the caller sets it."""

    return tuple(
        replace(clause, measured=executable)
        if clause.key == f"{COMPILE_COST}.executable_size"
        else clause
        for clause in _passing_lane_clauses()
    )


def test_the_strong_row_reaches_the_residual_its_refusal_is_not_from() -> None:
    """Show the instrument sees the state's known-present pass and failure.

    The residual and the row residual are at their bounds, and the boundary
    level is beyond its own; a receipt that had lost any of these would fail
    here rather than produce a verdict on nothing.
    """

    record = _receipt()
    clauses = _clause_values()
    assert record["status"] == "solved"
    assert record["realised_cells"] > 1000
    # the solver's own verdict: converged, rows qualified, no bound refusal
    assert record["solve"]["qualified"] is True
    assert record["solve"]["row_qualified"] is True
    assert clauses["row_qualified"] is True
    assert not any(bool(value) for value in clauses["bound_refusal"])
    # and the measured values this test judges
    assert float(clauses["terminal_global_residual"]) <= 1.0e-12
    assert float(clauses["row_residual_sup"]) <= min(
        float(value) for value in clauses["row_tolerance_pitches"]
    )
    assert float(clauses["axis_error_pitches"]) <= float(clauses["axis_limit_pitches"])
    failing = float(clauses["net_boundary_level_over_span"])
    assert abs(failing) > float(clauses["boundary_limit_over_span"])


def test_strong_1000_is_refused_by_the_joint_predicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The state is refused, and the boundary-level clause is what names it."""

    _residual_only(monkeypatch)
    acceptance = evaluate(
        "strong-rotation-compact-static-1000",
        CENTROID,
        _recorded_clauses(_receipt()),
    )

    assert acceptance.state == "refused"
    assert f"{CONSTRAINT_ROW}.boundary_level" in acceptance.failing_clauses
    # the residual and the row residual pass, so the refusal is not from them
    assert acceptance.verdict(GLOBAL_RESIDUAL).state == "pass"
    assert acceptance.verdict(f"{CONSTRAINT_ROW}.centroid").state == "pass"
    assert acceptance.verdict(f"{NULL_POSITION}.axis").state == "pass"
    # a recorded clause with no measurement is reported, never read as a pass
    assert f"{COMPILE_COST}.programs_per_shape" in acceptance.unmeasured_clauses
    assert f"{TRACING}.jit_and_vmap" in acceptance.unmeasured_clauses


def test_the_boundary_clause_decides_an_otherwise_admitted_row() -> None:
    """Every clause holds on the control; the boundary clause alone flips it."""

    admitted = evaluate("centroid-control", CENTROID, _centroid_row(5.0e-4))
    assert admitted.state == "admitted"
    assert admitted.failing_clauses == ()

    refused = evaluate("centroid-control", CENTROID, _centroid_row(2.7400499146e-2))
    assert refused.state == "refused"
    assert refused.failing_clauses == (f"{CONSTRAINT_ROW}.boundary_level",)


def test_a_required_clause_without_a_measurement_is_incomplete() -> None:
    """A row carrying no map-fidelity measurement is incomplete, not admitted."""

    clauses = [
        clause for clause in _centroid_row(5.0e-4) if clause.family != MAP_FIDELITY
    ]
    acceptance = evaluate("analytic-without-a-map-clause", ANALYTIC, clauses)

    assert acceptance.state == "incomplete"
    assert MAP_FIDELITY in acceptance.unmeasured_clauses
    assert not acceptance.admitted


def test_an_air_core_row_without_support_or_boundary_clauses_is_incomplete() -> None:
    """Support stability and the boundary class are required where declared."""

    acceptance = evaluate(
        "air-core-without-declarations", AIR_CORE, _centroid_row(5.0e-4)
    )

    assert acceptance.state == "incomplete"
    assert SUPPORT_STABILITY in acceptance.unmeasured_clauses
    assert BOUNDARY_CLASS in acceptance.unmeasured_clauses


def test_map_fidelity_is_recorded_but_not_judged_on_a_centroid_row() -> None:
    """The centroid row's map difference is kept on the verdict and never refuses it."""

    clauses = _recorded_clauses(_receipt())
    acceptance = evaluate("strong-rotation-compact-static-1000", CENTROID, clauses)
    verdict = acceptance.verdict(MAP_FIDELITY)

    assert verdict.state == "not_applicable"
    assert verdict.measured == float(_clause_values()["max_difference_over_span"])
    assert verdict.bound == float(_clause_values()["max_difference_limit"])
    assert MAP_FIDELITY not in acceptance.failing_clauses


def test_an_unknown_row_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown acceptance row kind"):
        evaluate("row", "unclassified", _centroid_row(5.0e-4))


def test_the_production_predicate_requires_the_joint_clause_set() -> None:
    """No residual-only path is reachable from the production module."""

    required = joint_acceptance._REQUIRED[CENTROID]
    assert GLOBAL_RESIDUAL in required
    assert CONSTRAINT_ROW in required
    assert NULL_POSITION in required
    assert COMPILE_COST in required
    assert TRACING in required
    assert MAP_FIDELITY not in required


def test_the_null_position_clause_cannot_be_loosened_past_one_pitch() -> None:
    """A row that declares a wider null tolerance is still judged at one pitch."""

    clauses = tuple(
        Clause(
            clause.key,
            clause.family,
            2.0 if clause.family == NULL_POSITION else clause.measured,
            5.0 if clause.family == NULL_POSITION else clause.bound,
            comparison=clause.comparison,
            scale=clause.scale,
            detail=clause.detail,
        )
        for clause in _centroid_row(5.0e-4)
    )
    acceptance = evaluate("loose-null-control", CENTROID, clauses)

    assert acceptance.state == "refused"
    assert acceptance.failing_clauses == (f"{NULL_POSITION}.axis",)
    assert acceptance.verdict(f"{NULL_POSITION}.axis").bound == 1.0


def test_each_constraint_row_is_judged_at_its_own_declared_scale() -> None:
    """A row is judged at its own scale, never at another row's tighter one."""

    clauses = (
        Clause(GLOBAL_RESIDUAL, GLOBAL_RESIDUAL, 1.0e-14, 1.0e-12),
        Clause(
            f"{CONSTRAINT_ROW}.centroid_r",
            CONSTRAINT_ROW,
            1.0e-4,
            1.0e-4,
            comparison=MAGNITUDE,
        ),
        # above the tightest row tolerance and inside its own declared tolerance
        Clause(
            f"{CONSTRAINT_ROW}.centroid_z",
            CONSTRAINT_ROW,
            5.0e-4,
            1.0e-3,
            comparison=MAGNITUDE,
        ),
        Clause(f"{NULL_POSITION}.axis", NULL_POSITION, 0.021, 0.1),
        *_passing_lane_clauses(),
    )
    admitted = evaluate("per-row-scale-control", CENTROID, clauses)

    assert admitted.state == "admitted"
    assert admitted.verdict(f"{CONSTRAINT_ROW}.centroid_z").state == "pass"

    over = tuple(
        replace(clause, measured=2.0e-3)
        if clause.key == f"{CONSTRAINT_ROW}.centroid_z"
        else clause
        for clause in clauses
    )
    refused = evaluate("per-row-scale-control", CENTROID, over)

    assert refused.state == "refused"
    assert refused.failing_clauses == (f"{CONSTRAINT_ROW}.centroid_z",)


def test_declared_nulls_are_judged_when_the_axis_clause_is_absent() -> None:
    """A missing axis clause still leaves a verdict for every declared X-point."""

    clauses = (
        Clause(GLOBAL_RESIDUAL, GLOBAL_RESIDUAL, 1.0e-14, 1.0e-12),
        Clause(
            f"{CONSTRAINT_ROW}.centroid",
            CONSTRAINT_ROW,
            1.0e-15,
            1.9e-4,
            comparison=MAGNITUDE,
        ),
        Clause(f"{NULL_POSITION}.x_point_upper", NULL_POSITION, 0.4, 1.0),
        Clause(f"{NULL_POSITION}.x_point_lower", NULL_POSITION, 2.0, 1.0),
        *_passing_lane_clauses(),
    )
    acceptance = evaluate("nulls-without-axis", CENTROID, clauses)

    assert f"{NULL_POSITION}.axis" in acceptance.unmeasured_clauses
    assert acceptance.verdict(f"{NULL_POSITION}.x_point_upper").state == "pass"
    assert acceptance.verdict(f"{NULL_POSITION}.x_point_lower").state == "fail"
    assert acceptance.failing_clauses == (f"{NULL_POSITION}.x_point_lower",)


def _analytic_row(map_measured: float = 5.0e-3) -> tuple[Clause, ...]:
    """An analytic row whose map-fidelity clause is set here, not read from a record."""

    return (
        Clause(GLOBAL_RESIDUAL, GLOBAL_RESIDUAL, 1.0e-14, 1.0e-12),
        Clause(
            f"{CONSTRAINT_ROW}.centroid",
            CONSTRAINT_ROW,
            1.0e-15,
            1.9e-4,
            comparison=MAGNITUDE,
        ),
        Clause(f"{NULL_POSITION}.axis", NULL_POSITION, 0.021, 1.0),
        Clause(
            MAP_FIDELITY,
            MAP_FIDELITY,
            map_measured,
            1.0e-2,
            scale="relative sup of the mapped flux",
        ),
        *_passing_lane_clauses(),
    )


def test_an_analytic_row_over_the_map_fidelity_bound_is_refused() -> None:
    """The map-fidelity clause refuses an analytic row on its own measured value."""

    admitted = evaluate("analytic-map-control", ANALYTIC, _analytic_row(5.0e-3))
    assert admitted.state == "admitted"
    assert admitted.verdict(MAP_FIDELITY).state == "pass"

    refused = evaluate("analytic-map-control", ANALYTIC, _analytic_row(5.0e-2))
    assert refused.state == "refused"
    assert refused.failing_clauses == (MAP_FIDELITY,)
    verdict = refused.verdict(MAP_FIDELITY)
    assert verdict.measured == 5.0e-2
    assert verdict.bound == 1.0e-2


def _air_core_row(support_changes: float = 0.0, boundary_class: str = "limited"):
    """An air-core row whose support and boundary-class clauses are set here."""

    return (
        Clause(GLOBAL_RESIDUAL, GLOBAL_RESIDUAL, 1.0e-14, 1.0e-12),
        Clause(
            f"{CONSTRAINT_ROW}.centroid",
            CONSTRAINT_ROW,
            1.0e-15,
            1.9e-4,
            comparison=MAGNITUDE,
        ),
        Clause(f"{NULL_POSITION}.axis", NULL_POSITION, 0.021, 1.0),
        Clause(
            f"{SUPPORT_STABILITY}.support_changes",
            SUPPORT_STABILITY,
            support_changes,
            0.0,
            comparison=MAGNITUDE,
            scale="cells changing support between two map applications",
        ),
        Clause(
            f"{BOUNDARY_CLASS}.read",
            BOUNDARY_CLASS,
            boundary_class,
            "limited",
            comparison=EQUALITY,
            scale="reported boundary class",
        ),
        *_passing_lane_clauses(),
    )


def test_an_air_core_row_over_the_support_stability_bound_is_refused() -> None:
    """A cell that changes support refuses the row, no matter the other clauses."""

    admitted = evaluate("air-core-control", AIR_CORE, _air_core_row())
    assert admitted.state == "admitted"
    assert admitted.verdict(f"{SUPPORT_STABILITY}.support_changes").state == "pass"

    refused = evaluate("air-core-control", AIR_CORE, _air_core_row(2.0))
    assert refused.state == "refused"
    assert refused.failing_clauses == (f"{SUPPORT_STABILITY}.support_changes",)


def test_an_air_core_row_whose_boundary_class_moves_is_refused() -> None:
    """A boundary class other than the declared one refuses the row."""

    refused = evaluate(
        "air-core-control", AIR_CORE, _air_core_row(boundary_class="diverted")
    )
    assert refused.state == "refused"
    assert refused.failing_clauses == (f"{BOUNDARY_CLASS}.read",)
    verdict = refused.verdict(f"{BOUNDARY_CLASS}.read")
    assert verdict.measured == "diverted"
    assert verdict.bound == "limited"
