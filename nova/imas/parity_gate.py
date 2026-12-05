"""Bank per-slice parity verdicts for a benchmark shot cohort.

The module reads no machine source of its own. A caller supplies the served
entry's corrected solve inputs, the four reconstruction components its machine
adapter builds, and the reference geometry the completed solve is scored
against. From those the gate separates the slices a moment solver refuses,
scores the rest through the generalised parity chain, expands the shot-level
scorecard into every registered metric for each aligned slice, and persists
both machine-readable evidence and compact figures. An unavailable reference
row is a recorded skip; a non-finite metric on an otherwise aligned row is a
scored failure rather than a silent omission.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field as dataclass_field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from nova.imas.entry_solve_inputs import EntrySolveInputs
from nova.imas.parity_chain import (
    ParityChainResult,
    moment_seed_support,
    score_parity_chain,
    sensor_scales,
)
from nova.imas.reference_parity import (
    ReferenceGeometry,
    RefereedParityResult,
    compare_reference_geometry,
    score_against_reference,
)
from nova.imas.parity_tolerances import (
    SCORECARD_FIELDS,
    MagneticsBudgetClass,
    ScorecardField,
    registered_tolerances,
    scorecard_verdicts,
)
from nova.io.json import write_atomic

DEFAULT_ARTIFACT = Path("docs/figures/spine-efit-parity/frozen-six-scorecard.json")
DEFAULT_FIGURE_DIR = DEFAULT_ARTIFACT.parent


@dataclass(frozen=True)
class ScoredSlice:
    """One reference-aligned slice carrying every registered metric verdict."""

    shot: int
    slice_index: int
    time_s: float
    reference_time_s: float
    metrics: Mapping[str, float]
    verdicts: Mapping[str, bool]


@dataclass(frozen=True)
class SkippedSlice:
    """One reconstruction slice excluded for an explicit reference cause."""

    shot: int
    slice_index: int
    time_s: float
    cause: str
    details: Mapping[str, Any] = dataclass_field(default_factory=dict)


@dataclass(frozen=True)
class ProductionShotScore:
    """Supported reconstruction rows plus corrected-input-only seed skips."""

    shot: int
    available_slices: int
    source_slice_indices: tuple[int, ...]
    result: RefereedParityResult | None
    skipped_slices: tuple[SkippedSlice, ...]
    magnetics_budget: MagneticsBudgetClass
    min_cells: int
    absent: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShotSummary:
    """Coverage and per-metric pass fractions for one requested shot."""

    shot: int
    available_slices: int
    scored_slices: int
    skipped_slices: int
    skip_causes: Mapping[str, int]
    pass_fraction_by_metric: Mapping[str, float]
    verdict_by_metric: Mapping[str, bool] = dataclass_field(default_factory=dict)


@dataclass(frozen=True)
class PartitionCoverage:
    """One disjoint source-slice interval contributing to a complete report."""

    shot: int
    slice_start: int
    slice_stop: int
    scored_slices: int
    skipped_slices: int
    artifact: str


@dataclass(frozen=True)
class FrozenGateReport:
    """Banked result for the complete requested shot cohort."""

    generated_at: str
    requested_shots: tuple[int, ...]
    completed_shots: tuple[int, ...]
    incomplete_shots: tuple[int, ...]
    not_attempted_shots: tuple[int, ...]
    magnetics_budget: str
    status: str
    scored_slices: tuple[ScoredSlice, ...]
    skipped_slices: tuple[SkippedSlice, ...]
    shot_summaries: tuple[ShotSummary, ...]
    pass_fraction_by_metric: Mapping[str, float]
    run_errors: Mapping[int, str]
    figures: tuple[str, ...]
    partitions: tuple[PartitionCoverage, ...] = ()
    radial_points: int | None = None
    vertical_points: int | None = None
    min_cells: int | None = None
    verdict_by_metric: Mapping[str, bool] = dataclass_field(default_factory=dict)


@dataclass(frozen=True)
class SlicePartitionReport:
    """Durable score rows for one disjoint interval of a production shot."""

    generated_at: str
    shot: int
    available_slices: int
    slice_start: int
    slice_stop: int
    radial_points: int
    vertical_points: int
    min_cells: int
    magnetics_budget: str
    scored_slices: tuple[ScoredSlice, ...]
    skipped_slices: tuple[SkippedSlice, ...]


def _select_inputs(
    inputs: EntrySolveInputs, indices: tuple[int, ...]
) -> EntrySolveInputs:
    """Select corrected solve rows while preserving their channel metadata."""

    rows = np.asarray(indices, dtype=int)
    plasma = (
        None
        if inputs.plasma_current_a is None
        else np.asarray(inputs.plasma_current_a)[rows]
    )
    return replace(
        inputs,
        time_s=np.asarray(inputs.time_s)[rows],
        coil_currents_a=np.asarray(inputs.coil_currents_a)[rows],
        sensor_signals=np.asarray(inputs.sensor_signals)[rows],
        plasma_current_a=plasma,
    )


def _score_completed_chain(
    chain: ParityChainResult, reference: ReferenceGeometry
) -> RefereedParityResult:
    """Score reference rows or retain an explicit empty comparison for skipping."""

    geometry = compare_reference_geometry(
        chain.scorecard.time_s, chain.topology, reference
    )
    if geometry.usable_slice_count:
        return score_against_reference(chain, reference)
    return RefereedParityResult(chain, reference, geometry)


def score_shot(
    shot: int,
    *,
    inputs: EntrySolveInputs,
    components: Any,
    reference: ReferenceGeometry,
    slice_start: int = 0,
    slice_stop: int | None = None,
    radial_points: int = 33,
    vertical_points: int = 49,
) -> ProductionShotScore:
    """Score one corrected-input interval through the caller's components.

    ``components`` supplies the moment solver, the profile solver, the topology
    labeler and the temporal scorer a machine adapter builds; ``reference`` is
    the independent geometry the completed solve is scored against. The gate
    reads neither from a source of its own.
    """

    stop = inputs.slice_count if slice_stop is None else int(slice_stop)
    start = int(slice_start)
    if start < 0 or stop <= start or stop > inputs.slice_count:
        raise ValueError(
            f"slice interval [{start}, {stop}) must lie within "
            f"[0, {inputs.slice_count})"
        )
    full_shot_scale = sensor_scales(inputs.sensor_signals, None)
    selected = _select_inputs(inputs, tuple(range(start, stop)))
    indices, seeds, refused, scale = moment_seed_support(
        components.moment_solver,
        components.profile_solver,
        selected,
        sensor_scale=full_shot_scale,
        source_slice_offset=start,
    )
    times = np.asarray(selected.time_s, dtype=float)
    skipped = tuple(
        SkippedSlice(
            shot=int(shot),
            slice_index=int(source_index),
            time_s=float(times[int(source_index) - start]),
            cause=str(condition),
            details=dict(details),
        )
        for source_index, condition, details in refused
    )
    result: RefereedParityResult | None = None
    absent: tuple[str, ...] = ()
    if indices:
        supported = _select_inputs(
            selected, tuple(int(index) - start for index in indices)
        )
        chain = score_parity_chain(
            supported,
            moment_solver=components.moment_solver,
            profile_solver=components.profile_solver,
            topology_labeler=components.topology_labeler,
            temporal_scorer=components.temporal_scorer,
            sensor_scale=scale,
            magnetics_budget=MagneticsBudgetClass.SOURCE_CUTOVER,
        )
        absent = tuple(getattr(chain, "absent", ()))
        result = _score_completed_chain(chain, reference)
    else:
        absent = tuple(inputs.absent)
    return ProductionShotScore(
        shot=int(shot),
        available_slices=inputs.slice_count,
        source_slice_indices=indices,
        result=result,
        skipped_slices=skipped,
        magnetics_budget=MagneticsBudgetClass.SOURCE_CUTOVER,
        min_cells=int(components.moment_solver.config.min_cells),
        absent=absent,
    )


def _slice_metrics(result: RefereedParityResult, index: int) -> dict[str, float]:
    """Expand one aligned result row into the exact registered field schema."""

    scorecard = result.scorecard
    geometry = result.geometry_scores
    chain = result.chain
    fixed_point_defect = float(np.asarray(chain.solve.residual)[index])
    profile_residual = float(
        np.asarray(scorecard.physics.profile_residual, dtype=float)[index]
    )
    core = np.asarray(chain.topology.core_mask, dtype=bool)[index]
    metrics = {
        ScorecardField.MAGNETIC_AXIS_DISTANCE_M.value: float(
            geometry.magnetic_axis_distance_m[index]
        ),
        ScorecardField.LCFS_DISTANCE_M.value: float(geometry.lcfs_distance_m[index]),
        ScorecardField.X_POINT_DISTANCE_M.value: float(
            geometry.x_point_distance_m[index]
        ),
        ScorecardField.TOPOLOGY_CLASS_AGREEMENT_FRACTION.value: float(
            geometry.topology_class_agreement[index]
        ),
        ScorecardField.PROFILE_RESIDUAL_RMS.value: abs(profile_residual),
        ScorecardField.FIXED_POINT_DEFECT.value: abs(fixed_point_defect),
        ScorecardField.MAGNETICS_RESIDUAL_WHITENED_RMS.value: float(
            scorecard.physics.whitened_raw_magnetics_residual[index]
        ),
        ScorecardField.CONVERGED_FRACTION.value: float(
            math.isfinite(fixed_point_defect) and fixed_point_defect < 1.0e-8
        ),
        ScorecardField.CONFINED_FRACTION.value: float(np.any(core)),
        ScorecardField.ITERATION_COUNT.value: float(
            scorecard.solve_health.iteration_count[index]
        ),
        ScorecardField.THROUGHPUT_SLICES_PER_CORE_S.value: float(
            scorecard.solve_health.throughput_slices_per_second[index]
        ),
        ScorecardField.CURRENT_DIFFUSION_FLUX_LEDGER_RMS_FRACTION.value: abs(
            float(scorecard.temporal.current_diffusion_flux_ledger_consistency[index])
        ),
    }
    if set(metrics) != SCORECARD_FIELDS:
        raise RuntimeError("per-slice parity metrics do not match the registry")
    return metrics


def _score_result(
    result: RefereedParityResult | None,
    *,
    shot: int | None = None,
    source_slice_indices: tuple[int, ...] | None = None,
    initial_skips: tuple[SkippedSlice, ...] = (),
    available_slices: int | None = None,
) -> tuple[list[ScoredSlice], list[SkippedSlice], ShotSummary]:
    """Score all aligned slices and retain every unaligned row with its cause."""

    if result is None:
        if shot is None or available_slices is None:
            raise ValueError("an empty shot result requires shot and coverage counts")
        pass_fractions = {field: float("nan") for field in sorted(SCORECARD_FIELDS)}
        verdicts = {field: False for field in sorted(SCORECARD_FIELDS)}
        causes = Counter(row.cause for row in initial_skips)
        summary = ShotSummary(
            shot=int(shot),
            available_slices=int(available_slices),
            scored_slices=0,
            skipped_slices=len(initial_skips),
            skip_causes=dict(sorted(causes.items())),
            pass_fraction_by_metric=pass_fractions,
            verdict_by_metric=verdicts,
        )
        return [], list(initial_skips), summary

    scorecard = result.scorecard
    geometry = result.geometry_scores
    scored: list[ScoredSlice] = []
    skipped = list(initial_skips)
    if source_slice_indices is None:
        source_slice_indices = tuple(range(scorecard.slice_count))
    if len(source_slice_indices) != scorecard.slice_count:
        raise ValueError("source slice indices do not match the scorecard rows")
    for index, (slice_index, time_s) in enumerate(
        zip(
            source_slice_indices,
            np.asarray(scorecard.time_s, dtype=float),
            strict=True,
        )
    ):
        if not bool(geometry.usable_reference[index]):
            reference_index = int(geometry.reference_index[index])
            cause = (
                "no-reference-within-time-tolerance"
                if reference_index < 0
                else "reference-geometry-unusable"
            )
            skipped.append(
                SkippedSlice(
                    shot=int(scorecard.shot),
                    slice_index=int(slice_index),
                    time_s=float(time_s),
                    cause=cause,
                )
            )
            continue

        metrics = _slice_metrics(result, index)
        verdicts = dict(scorecard_verdicts(metrics, scorecard.magnetics_budget))
        scored.append(
            ScoredSlice(
                shot=int(scorecard.shot),
                slice_index=int(slice_index),
                time_s=float(time_s),
                reference_time_s=float(geometry.reference_time_s[index]),
                metrics=metrics,
                verdicts=verdicts,
            )
        )

    pass_fractions = {
        field: (
            float(np.mean([row.verdicts[field] for row in scored]))
            if scored
            else float("nan")
        )
        for field in sorted(SCORECARD_FIELDS)
    }
    verdicts = {
        field: bool(scored) and all(row.verdicts[field] for row in scored)
        for field in sorted(SCORECARD_FIELDS)
    }
    causes = Counter(row.cause for row in skipped)
    summary = ShotSummary(
        shot=int(scorecard.shot),
        available_slices=(
            int(scorecard.slice_count)
            if available_slices is None
            else int(available_slices)
        ),
        scored_slices=len(scored),
        skipped_slices=len(skipped),
        skip_causes=dict(sorted(causes.items())),
        pass_fraction_by_metric=pass_fractions,
        verdict_by_metric=verdicts,
    )
    return scored, skipped, summary


def _json_value(value: Any) -> Any:
    """Convert dataclass and NumPy values to strict JSON-compatible values."""

    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _bank_report(report: Any, path: Path) -> None:
    """Write the scorecard atomically as strict, deterministic JSON."""

    write_atomic(path, _json_value(asdict(report)), indent=2, newline=True)


def bank_shot_partition(
    shot: int,
    *,
    inputs: EntrySolveInputs,
    components: Any,
    reference: ReferenceGeometry,
    slice_start: int,
    slice_stop: int,
    artifact_path: Path | str,
    radial_points: int = 33,
    vertical_points: int = 49,
) -> SlicePartitionReport:
    """Score and durably bank every row in one source-slice interval."""

    outcome = score_shot(
        int(shot),
        inputs=inputs,
        components=components,
        reference=reference,
        radial_points=radial_points,
        vertical_points=vertical_points,
        slice_start=slice_start,
        slice_stop=slice_stop,
    )
    scored, skipped, _summary = _score_result(
        outcome.result,
        shot=outcome.shot,
        source_slice_indices=outcome.source_slice_indices,
        initial_skips=outcome.skipped_slices,
        available_slices=outcome.available_slices,
    )
    expected_indices = set(range(int(slice_start), int(slice_stop)))
    observed_indices = {row.slice_index for row in scored}
    observed_indices.update(row.slice_index for row in skipped)
    if observed_indices != expected_indices or len(scored) + len(skipped) != len(
        expected_indices
    ):
        raise RuntimeError(
            "partition rows do not cover their source interval exactly once"
        )
    report = SlicePartitionReport(
        generated_at=datetime.now(UTC).isoformat(),
        shot=int(shot),
        available_slices=outcome.available_slices,
        slice_start=int(slice_start),
        slice_stop=int(slice_stop),
        radial_points=int(radial_points),
        vertical_points=int(vertical_points),
        min_cells=outcome.min_cells,
        magnetics_budget=str(outcome.magnetics_budget),
        scored_slices=tuple(scored),
        skipped_slices=tuple(skipped),
    )
    _bank_report(report, Path(artifact_path))
    return report


def _read_partition(path: Path) -> SlicePartitionReport:
    """Read a strict partition artifact into its typed representation."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    return SlicePartitionReport(
        generated_at=str(payload["generated_at"]),
        shot=int(payload["shot"]),
        available_slices=int(payload["available_slices"]),
        slice_start=int(payload["slice_start"]),
        slice_stop=int(payload["slice_stop"]),
        radial_points=int(payload["radial_points"]),
        vertical_points=int(payload["vertical_points"]),
        min_cells=int(payload["min_cells"]),
        magnetics_budget=str(payload["magnetics_budget"]),
        scored_slices=tuple(ScoredSlice(**row) for row in payload["scored_slices"]),
        skipped_slices=tuple(SkippedSlice(**row) for row in payload["skipped_slices"]),
    )


def aggregate_scorecard_partitions(
    partition_paths: tuple[Path | str, ...],
    *,
    artifact_path: Path | str,
    shot: int = 21978,
    radial_points: int = 33,
    vertical_points: int = 49,
    min_cells: int = 5,
) -> FrozenGateReport:
    """Atomically bank a shot only when partitions cover every source row once."""

    paths = tuple(Path(path) for path in partition_paths)
    if not paths:
        raise ValueError("at least one partition artifact is required")
    reports = sorted(
        ((path, _read_partition(path)) for path in paths),
        key=lambda item: item[1].slice_start,
    )
    available_values = {report.available_slices for _path, report in reports}
    if len(available_values) != 1:
        raise ValueError("partition artifacts disagree on available slice count")
    available = available_values.pop()
    expected_start = 0
    budgets: set[str] = set()
    scored: list[ScoredSlice] = []
    skipped: list[SkippedSlice] = []
    coverage: list[PartitionCoverage] = []
    for path, report in reports:
        observed_metadata = (
            report.shot,
            report.radial_points,
            report.vertical_points,
            report.min_cells,
        )
        expected_metadata = (int(shot), radial_points, vertical_points, min_cells)
        if observed_metadata != expected_metadata:
            raise ValueError(
                f"partition {path} metadata {observed_metadata} must be "
                f"{expected_metadata}"
            )
        if report.slice_start != expected_start:
            raise ValueError(
                f"partition coverage expected slice {expected_start}, "
                f"found {report.slice_start}"
            )
        if report.slice_stop <= report.slice_start:
            raise ValueError(f"partition {path} has an empty or reversed interval")
        rows = (*report.scored_slices, *report.skipped_slices)
        observed_indices = [row.slice_index for row in rows]
        expected_indices = list(range(report.slice_start, report.slice_stop))
        if sorted(observed_indices) != expected_indices or len(observed_indices) != len(
            set(observed_indices)
        ):
            raise ValueError(
                f"partition {path} does not cover its interval exactly once"
            )
        for row in report.scored_slices:
            if (
                set(row.metrics) != SCORECARD_FIELDS
                or set(row.verdicts) != SCORECARD_FIELDS
            ):
                raise ValueError(f"partition {path} carries an invalid scorecard row")
        budgets.add(report.magnetics_budget)
        scored.extend(report.scored_slices)
        skipped.extend(report.skipped_slices)
        coverage.append(
            PartitionCoverage(
                shot=report.shot,
                slice_start=report.slice_start,
                slice_stop=report.slice_stop,
                scored_slices=len(report.scored_slices),
                skipped_slices=len(report.skipped_slices),
                artifact=str(path.resolve()),
            )
        )
        expected_start = report.slice_stop
    if expected_start != available:
        raise ValueError(
            f"partition coverage stops at {expected_start}, expected {available}"
        )
    if len(budgets) != 1:
        raise ValueError(f"partitions carry mixed magnetics budgets: {budgets}")
    if len(scored) + len(skipped) != available:
        raise RuntimeError("aggregated rows do not equal the available slice count")
    pass_fractions = {
        field: (
            float(np.mean([row.verdicts[field] for row in scored]))
            if scored
            else float("nan")
        )
        for field in sorted(SCORECARD_FIELDS)
    }
    verdicts = {
        field: bool(scored) and all(row.verdicts[field] for row in scored)
        for field in sorted(SCORECARD_FIELDS)
    }
    causes = Counter(row.cause for row in skipped)
    summary = ShotSummary(
        shot=int(shot),
        available_slices=available,
        scored_slices=len(scored),
        skipped_slices=len(skipped),
        skip_causes=dict(sorted(causes.items())),
        pass_fraction_by_metric=pass_fractions,
        verdict_by_metric=verdicts,
    )
    status = (
        "pass"
        if scored and all(all(row.verdicts.values()) for row in scored)
        else "fail"
    )
    report = FrozenGateReport(
        generated_at=datetime.now(UTC).isoformat(),
        requested_shots=(int(shot),),
        completed_shots=(int(shot),),
        incomplete_shots=(),
        not_attempted_shots=(),
        magnetics_budget=budgets.pop(),
        status=status,
        scored_slices=tuple(sorted(scored, key=lambda row: row.slice_index)),
        skipped_slices=tuple(sorted(skipped, key=lambda row: row.slice_index)),
        shot_summaries=(summary,),
        pass_fraction_by_metric=pass_fractions,
        run_errors={},
        figures=(),
        partitions=tuple(coverage),
        radial_points=int(radial_points),
        vertical_points=int(vertical_points),
        min_cells=int(min_cells),
        verdict_by_metric=verdicts,
    )
    _bank_report(report, Path(artifact_path))
    return report


def _read_shot_report(path: Path) -> FrozenGateReport:
    """Read an atomically banked single-shot report for cohort aggregation."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    return FrozenGateReport(
        generated_at=str(payload["generated_at"]),
        requested_shots=tuple(int(shot) for shot in payload["requested_shots"]),
        completed_shots=tuple(int(shot) for shot in payload["completed_shots"]),
        incomplete_shots=tuple(int(shot) for shot in payload["incomplete_shots"]),
        not_attempted_shots=tuple(int(shot) for shot in payload["not_attempted_shots"]),
        magnetics_budget=str(payload["magnetics_budget"]),
        status=str(payload["status"]),
        scored_slices=tuple(ScoredSlice(**row) for row in payload["scored_slices"]),
        skipped_slices=tuple(SkippedSlice(**row) for row in payload["skipped_slices"]),
        shot_summaries=tuple(ShotSummary(**row) for row in payload["shot_summaries"]),
        pass_fraction_by_metric=payload["pass_fraction_by_metric"],
        run_errors={int(shot): error for shot, error in payload["run_errors"].items()},
        figures=tuple(str(path) for path in payload["figures"]),
        partitions=tuple(PartitionCoverage(**row) for row in payload["partitions"]),
        radial_points=int(payload["radial_points"]),
        vertical_points=int(payload["vertical_points"]),
        min_cells=int(payload["min_cells"]),
        verdict_by_metric=payload["verdict_by_metric"],
    )


def aggregate_frozen_shot_reports(
    shot_report_paths: tuple[Path | str, ...],
    *,
    artifact_path: Path | str,
    shots: tuple[int, ...],
    radial_points: int = 33,
    vertical_points: int = 49,
    min_cells: int = 5,
) -> FrozenGateReport:
    """Bank a cohort only after validating every completed shot's exact coverage."""

    requested = tuple(int(shot) for shot in shots)
    if len(requested) != len(set(requested)):
        raise ValueError("requested frozen shots must be unique")
    by_shot: dict[int, FrozenGateReport] = {}
    for source_path in shot_report_paths:
        path = Path(source_path)
        report = _read_shot_report(path)
        if len(report.requested_shots) != 1:
            raise ValueError(f"shot report {path} must request exactly one shot")
        shot = report.requested_shots[0]
        if shot not in requested:
            raise ValueError(f"shot report {path} carries unrequested shot {shot}")
        if shot in by_shot:
            raise ValueError(f"multiple reports were supplied for shot {shot}")
        expected_metadata = (radial_points, vertical_points, min_cells)
        observed_metadata = (
            report.radial_points,
            report.vertical_points,
            report.min_cells,
        )
        if observed_metadata != expected_metadata:
            raise ValueError(
                f"shot report {path} metadata {observed_metadata} must be "
                f"{expected_metadata}"
            )
        if (
            report.completed_shots != (shot,)
            or report.incomplete_shots
            or report.not_attempted_shots
            or report.run_errors
            or len(report.shot_summaries) != 1
        ):
            raise ValueError(
                f"shot report {path} is not a completed single-shot result"
            )
        summary = report.shot_summaries[0]
        if summary.shot != shot:
            raise ValueError(f"shot report {path} summary names shot {summary.shot}")
        if (
            set(summary.pass_fraction_by_metric) != SCORECARD_FIELDS
            or set(summary.verdict_by_metric) != SCORECARD_FIELDS
            or set(report.pass_fraction_by_metric) != SCORECARD_FIELDS
            or set(report.verdict_by_metric) != SCORECARD_FIELDS
        ):
            raise ValueError(f"shot report {path} does not cover the registry exactly")
        rows = (*report.scored_slices, *report.skipped_slices)
        indices = [row.slice_index for row in rows]
        if (
            summary.available_slices != len(rows)
            or summary.scored_slices != len(report.scored_slices)
            or summary.skipped_slices != len(report.skipped_slices)
            or sorted(indices) != list(range(summary.available_slices))
            or len(indices) != len(set(indices))
            or any(row.shot != shot for row in rows)
        ):
            raise ValueError(f"shot report {path} does not cover every source row once")
        expected_start = 0
        for partition in report.partitions:
            if partition.shot != shot or partition.slice_start != expected_start:
                raise ValueError(f"shot report {path} has discontinuous partitions")
            if (
                partition.scored_slices + partition.skipped_slices
                != partition.slice_stop - partition.slice_start
            ):
                raise ValueError(f"shot report {path} has an incomplete partition")
            expected_start = partition.slice_stop
        if expected_start != summary.available_slices:
            raise ValueError(f"shot report {path} partition coverage is incomplete")
        by_shot[shot] = report

    completed = tuple(shot for shot in requested if shot in by_shot)
    not_attempted = tuple(shot for shot in requested if shot not in by_shot)
    reports = tuple(by_shot[shot] for shot in completed)
    budgets = {report.magnetics_budget for report in reports}
    if len(budgets) > 1:
        raise ValueError(f"shot reports carry mixed magnetics budgets: {budgets}")
    scored = tuple(row for report in reports for row in report.scored_slices)
    skipped = tuple(row for report in reports for row in report.skipped_slices)
    summaries = tuple(report.shot_summaries[0] for report in reports)
    partitions = tuple(report.partitions for report in reports)
    flat_partitions = tuple(row for group in partitions for row in group)
    pass_fractions = {
        field: (
            float(np.mean([row.verdicts[field] for row in scored]))
            if scored
            else float("nan")
        )
        for field in sorted(SCORECARD_FIELDS)
    }
    verdicts = {
        field: bool(scored) and all(row.verdicts[field] for row in scored)
        for field in sorted(SCORECARD_FIELDS)
    }
    status = (
        "incomplete" if not_attempted else "pass" if all(verdicts.values()) else "fail"
    )
    cohort = FrozenGateReport(
        generated_at=datetime.now(UTC).isoformat(),
        requested_shots=requested,
        completed_shots=completed,
        incomplete_shots=not_attempted,
        not_attempted_shots=not_attempted,
        magnetics_budget=next(iter(budgets), "not-scored"),
        status=status,
        scored_slices=scored,
        skipped_slices=skipped,
        shot_summaries=summaries,
        pass_fraction_by_metric=pass_fractions,
        run_errors={},
        figures=(),
        partitions=flat_partitions,
        radial_points=int(radial_points),
        vertical_points=int(vertical_points),
        min_cells=int(min_cells),
        verdict_by_metric=verdicts,
    )
    _bank_report(cohort, Path(artifact_path))
    return cohort


def _normalised_metric(
    rows: list[ScoredSlice], field: str, budget: MagneticsBudgetClass
) -> np.ndarray:
    """Return metric values divided by their registered threshold."""

    tolerance = registered_tolerances(budget)[field]
    return np.asarray([row.metrics[field] / tolerance.bound for row in rows])


def _write_figures(
    results: Mapping[int, RefereedParityResult],
    rows: list[ScoredSlice],
    figure_dir: Path,
) -> tuple[str, ...]:
    """Plot spatial, distributional and residual relationships from the run."""

    if not rows:
        return ()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    sources: list[str] = []

    completed = sorted(results)
    flux_figure, axes = plt.subplots(
        2, 3, figsize=(9.0, 5.0), constrained_layout=True, squeeze=False
    )
    for axis, shot in zip(axes.ravel(), completed, strict=False):
        flux = np.asarray(results[shot].chain.solve.flux)[0]
        if flux.ndim == 1:
            width = math.isqrt(flux.size)
            flux = (
                flux.reshape(width, width) if width * width == flux.size else flux[None]
            )
        image = axis.imshow(flux, origin="lower", aspect="auto", cmap="viridis")
        axis.set_title(str(shot))
        axis.set_xlabel("poloidal-grid index")
        axis.set_ylabel("poloidal-grid index")
        flux_figure.colorbar(image, ax=axis, shrink=0.72)
    for axis in axes.ravel()[len(completed) :]:
        axis.set_visible(False)
    flux_path = figure_dir / "flux-map-overlays.svg"
    flux_figure.suptitle("First scored reconstruction slice per shot")
    flux_figure.savefig(flux_path)
    plt.close(flux_figure)
    sources.append("/nova/figures/spine-efit-parity/flux-map-overlays.svg")

    boundary_fields = (
        ScorecardField.MAGNETIC_AXIS_DISTANCE_M.value,
        ScorecardField.LCFS_DISTANCE_M.value,
        ScorecardField.X_POINT_DISTANCE_M.value,
    )
    boundary_figure, boundary_axis = plt.subplots(figsize=(7.0, 3.8))
    boundary_axis.boxplot(
        [[row.metrics[field] * 1.0e3 for row in rows] for field in boundary_fields],
        tick_labels=("axis", "LCFS", "x-point"),
        showfliers=True,
    )
    boundary_axis.set_ylabel("distance (mm)")
    boundary_axis.set_title("Reference-boundary distance distributions")
    boundary_path = figure_dir / "boundary-distance-distributions.svg"
    boundary_figure.savefig(boundary_path, bbox_inches="tight")
    plt.close(boundary_figure)
    sources.append(
        "/nova/figures/spine-efit-parity/boundary-distance-distributions.svg"
    )

    residual_fields = (
        ScorecardField.PROFILE_RESIDUAL_RMS.value,
        ScorecardField.FIXED_POINT_DEFECT.value,
        ScorecardField.MAGNETICS_RESIDUAL_WHITENED_RMS.value,
        ScorecardField.CURRENT_DIFFUSION_FLUX_LEDGER_RMS_FRACTION.value,
    )
    residual_figure, residual_axis = plt.subplots(figsize=(8.0, 4.0))
    positions = np.arange(len(completed), dtype=float)
    width = 0.19
    budget = results[completed[0]].scorecard.magnetics_budget
    for offset, (field, label) in enumerate(
        zip(
            residual_fields,
            ("profile", "fixed point", "magnetics", "transport"),
            strict=True,
        )
    ):
        values = _normalised_metric(rows, field, budget)
        by_shot = [
            float(np.nanmedian(values[[row.shot == shot for row in rows]]))
            for shot in completed
        ]
        residual_axis.bar(
            positions + (offset - 1.5) * width, by_shot, width, label=label
        )
    residual_axis.axhline(1.0, color="black", linewidth=1.0, linestyle="--")
    residual_axis.set_xticks(positions, [str(shot) for shot in completed])
    residual_axis.set_ylabel("median / registered tolerance")
    residual_axis.set_title("Residual decomposition by registered channel group")
    residual_axis.legend(frameon=False)
    residual_path = figure_dir / "residual-decomposition.svg"
    residual_figure.savefig(residual_path, bbox_inches="tight")
    plt.close(residual_figure)
    sources.append("/nova/figures/spine-efit-parity/residual-decomposition.svg")
    return tuple(sources)


def bank_frozen_scorecard(
    scorer: Callable[[int], RefereedParityResult | ProductionShotScore],
    *,
    shots: tuple[int, ...],
    artifact_path: Path | str = DEFAULT_ARTIFACT,
    figure_dir: Path | str = DEFAULT_FIGURE_DIR,
    max_shots: int | None = None,
) -> FrozenGateReport:
    """Score every requested shot, bank coverage, and name every failed run.

    ``scorer`` supplies each shot's completed result; the gate holds no reader
    of its own, so a caller scores from whatever entry and components it owns.
    """

    if max_shots is not None and max_shots < 0:
        raise ValueError("max_shots must be non-negative")

    scored: list[ScoredSlice] = []
    skipped: list[SkippedSlice] = []
    summaries: list[ShotSummary] = []
    results: dict[int, RefereedParityResult] = {}
    completed_set: set[int] = set()
    errors: dict[int, str] = {}
    budgets: set[str] = set()

    attempted: list[int] = []
    for shot in shots:
        if max_shots is not None and len(attempted) >= max_shots:
            break
        attempted.append(int(shot))
        try:
            outcome = scorer(int(shot))
            if isinstance(outcome, ProductionShotScore):
                if int(outcome.shot) != int(shot):
                    raise ValueError(
                        f"scorer returned shot {outcome.shot} for request {shot}"
                    )
                shot_scored, shot_skipped, summary = _score_result(
                    outcome.result,
                    shot=outcome.shot,
                    source_slice_indices=outcome.source_slice_indices,
                    initial_skips=outcome.skipped_slices,
                    available_slices=outcome.available_slices,
                )
                budget = outcome.magnetics_budget
                figure_result = outcome.result
            else:
                result = outcome
                if int(result.scorecard.shot) != int(shot):
                    raise ValueError(
                        "scorer returned shot "
                        f"{result.scorecard.shot} for request {shot}"
                    )
                shot_scored, shot_skipped, summary = _score_result(result)
                budget = result.scorecard.magnetics_budget
                figure_result = result
            if int(summary.shot) != int(shot):
                raise ValueError(
                    f"score summary returned shot {summary.shot} for request {shot}"
                )
        except Exception as error:  # continue so the bank names every uncovered shot
            errors[int(shot)] = f"{type(error).__name__}: {error}"
            continue
        completed_set.add(int(shot))
        if figure_result is not None:
            results[int(shot)] = figure_result
        budgets.add(str(budget))
        scored.extend(shot_scored)
        skipped.extend(shot_skipped)
        summaries.append(summary)

    if len(budgets) > 1:
        raise ValueError(f"shots were scored with mixed magnetics budgets: {budgets}")
    completed = tuple(shot for shot in shots if shot in completed_set)
    incomplete = tuple(shot for shot in shots if shot not in completed_set)
    not_attempted = tuple(shot for shot in shots if shot not in attempted)
    figures = _write_figures(results, scored, Path(figure_dir))
    if incomplete:
        status = "incomplete"
    elif all(all(row.verdicts.values()) for row in scored) and scored:
        status = "pass"
    else:
        status = "fail"
    pass_fractions = {
        field: (
            float(np.mean([row.verdicts[field] for row in scored]))
            if scored
            else float("nan")
        )
        for field in sorted(SCORECARD_FIELDS)
    }
    verdicts = {
        field: bool(scored) and all(row.verdicts[field] for row in scored)
        for field in sorted(SCORECARD_FIELDS)
    }
    report = FrozenGateReport(
        generated_at=datetime.now(UTC).isoformat(),
        requested_shots=tuple(int(shot) for shot in shots),
        completed_shots=completed,
        incomplete_shots=incomplete,
        not_attempted_shots=not_attempted,
        magnetics_budget=next(iter(budgets), "not-scored"),
        status=status,
        scored_slices=tuple(scored),
        skipped_slices=tuple(skipped),
        shot_summaries=tuple(summaries),
        pass_fraction_by_metric=pass_fractions,
        run_errors=dict(sorted(errors.items())),
        figures=figures,
        verdict_by_metric=verdicts,
    )
    _bank_report(report, Path(artifact_path))
    return report


def print_frozen_gate_report(report: FrozenGateReport) -> None:
    """Print cohort coverage and every registered metric pass fraction."""

    print(f"status: {report.status}")
    print(f"completed_shots: {list(report.completed_shots)}")
    print(f"not_attempted_shots: {list(report.not_attempted_shots)}")
    for summary in report.shot_summaries:
        print(
            f"shot {summary.shot}: available={summary.available_slices} "
            f"scored={summary.scored_slices} skipped={summary.skipped_slices} "
            f"skip_causes={dict(summary.skip_causes)}"
        )
        for field, fraction in summary.pass_fraction_by_metric.items():
            verdict = "pass" if summary.verdict_by_metric[field] else "fail"
            print(f"  {field}: {fraction:.12g} ({verdict})")
    for shot, error in report.run_errors.items():
        print(f"shot {shot}: run_error={error}")
    print("overall_pass_fraction_by_metric:")
    for field, fraction in report.pass_fraction_by_metric.items():
        verdict = "pass" if report.verdict_by_metric[field] else "fail"
        print(f"  {field}: {fraction:.12g} ({verdict})")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--radial-points", type=int, default=33)
    parser.add_argument("--vertical-points", type=int, default=49)
    parser.add_argument("--shot", type=int)
    parser.add_argument("--aggregate-partitions", nargs="+", type=Path)
    parser.add_argument("--aggregate-shot-reports", nargs="+", type=Path)
    return parser


def main() -> None:
    """Aggregate banked partitions or shot reports into one cohort scorecard.

    Scoring a shot needs the caller's entry and reconstruction components, so
    it is a library call rather than a command line: this entry point only
    merges artifacts a caller has already banked.
    """

    args = _parser().parse_args()
    if args.aggregate_shot_reports:
        report = aggregate_frozen_shot_reports(
            tuple(args.aggregate_shot_reports),
            artifact_path=args.artifact_path,
            radial_points=args.radial_points,
            vertical_points=args.vertical_points,
        )
        print_frozen_gate_report(report)
        return
    if args.aggregate_partitions:
        if args.shot is None:
            raise ValueError("partition aggregation requires --shot")
        report = aggregate_scorecard_partitions(
            tuple(args.aggregate_partitions),
            artifact_path=args.artifact_path,
            shot=args.shot,
            radial_points=args.radial_points,
            vertical_points=args.vertical_points,
        )
        print_frozen_gate_report(report)
        return
    raise ValueError(
        "name --aggregate-partitions or --aggregate-shot-reports to bank a report"
    )


__all__ = [
    "DEFAULT_ARTIFACT",
    "DEFAULT_FIGURE_DIR",
    "FrozenGateReport",
    "PartitionCoverage",
    "ProductionShotScore",
    "ScoredSlice",
    "SlicePartitionReport",
    "ShotSummary",
    "SkippedSlice",
    "aggregate_frozen_shot_reports",
    "aggregate_scorecard_partitions",
    "bank_frozen_scorecard",
    "bank_shot_partition",
    "main",
    "print_frozen_gate_report",
    "score_shot",
]


if __name__ == "__main__":
    main()
