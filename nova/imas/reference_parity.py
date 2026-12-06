"""Score a completed reconstruction against an independent reference equilibrium.

The reconstruction chain deliberately takes no reference input.  This module
holds the comparison that runs afterwards: a reference is described by an
immutable record of its per-slice axis, boundary and x-point geometry, and a
completed chain is scored against the nearest reference row.  Nothing here
opens a source or names a machine; a caller supplies both the completed result
and the reference record, so the same comparison serves any equilibrium code's
published geometry.

Geometry comparisons are reduced with the median, matching the frozen
benchmark aggregation used to register the geometry tolerances.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from nova.equilibrium.boundary_comparison import closed_boundary_separation_m
from nova.imas.parity_chain import ParityChainResult, TopologyLabels
from nova.imas.parity_tolerances import ScorecardField


class ReferenceParityError(ValueError):
    """A reference record or a comparison cannot be completed."""


def readonly_array(values: Any, *, dtype: Any = float) -> np.ndarray:
    """Return an owned immutable array."""

    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def valid_points(points: np.ndarray) -> np.ndarray:
    """Identify finite poloidal-plane positions within a generous machine bound."""

    return (
        np.all(np.isfinite(points), axis=-1)
        & (points[..., 0] > 0.0)
        & (points[..., 0] < 10.0)
        & (np.abs(points[..., 1]) < 10.0)
    )


@dataclass(frozen=True)
class ReferenceGeometry:
    """Immutable per-slice reference geometry a completed solve is scored against."""

    shot: int
    time_s: np.ndarray
    magnetic_axis_m: np.ndarray
    lcfs_m: np.ndarray
    x_points_m: np.ndarray
    diverted: np.ndarray
    usable: np.ndarray

    def __post_init__(self) -> None:
        """Reject arrays that cannot describe the same catalogue slices."""

        count = int(np.asarray(self.time_s).size)
        expected = {
            "magnetic_axis_m": (count, 2),
            "x_points_m": (count, 2, 2),
            "diverted": (count,),
            "usable": (count,),
        }
        observed = {name: np.asarray(getattr(self, name)).shape for name in expected}
        if observed != expected:
            raise ReferenceParityError(
                "reference geometry shapes disagree: "
                f"expected {expected}, observed {observed}"
            )
        lcfs = np.asarray(self.lcfs_m)
        if lcfs.ndim != 3 or lcfs.shape[0] != count or lcfs.shape[2] != 2:
            raise ReferenceParityError(
                "reference LCFS must have shape (slice_count, point_count, 2)"
            )

    @property
    def slice_count(self) -> int:
        """Return the number of reference catalogue rows."""

        return int(self.time_s.size)

    @property
    def usable_slice_count(self) -> int:
        """Return the number of rows carrying an axis and a boundary."""

        return int(np.count_nonzero(self.usable))


@dataclass(frozen=True)
class ReferenceGeometryScores:
    """Per-slice comparisons and their shot-level reductions."""

    reference_index: np.ndarray
    reference_time_s: np.ndarray
    usable_reference: np.ndarray
    magnetic_axis_distance_m: np.ndarray
    lcfs_distance_m: np.ndarray
    x_point_distance_m: np.ndarray
    x_point_distance_failure_cause: np.ndarray
    topology_class_agreement: np.ndarray

    @property
    def usable_slice_count(self) -> int:
        """Return how many solve slices aligned to usable reference geometry."""

        return int(np.count_nonzero(self.usable_reference))

    @property
    def aggregates(self) -> dict[str, float]:
        """Return the four registered geometry metrics."""

        values = {
            ScorecardField.MAGNETIC_AXIS_DISTANCE_M.value: finite_median(
                self.magnetic_axis_distance_m, "magnetic-axis distance"
            ),
            ScorecardField.LCFS_DISTANCE_M.value: finite_median(
                self.lcfs_distance_m, "LCFS distance"
            ),
            ScorecardField.X_POINT_DISTANCE_M.value: finite_median(
                self.x_point_distance_m,
                "x-point distance",
                failure_causes=self.x_point_distance_failure_cause,
            ),
            ScorecardField.TOPOLOGY_CLASS_AGREEMENT_FRACTION.value: finite_mean(
                self.topology_class_agreement, "topology-class agreement"
            ),
        }
        return values


@dataclass(frozen=True)
class RefereedParityResult:
    """A completed reconstruction plus its score-only reference comparison."""

    chain: ParityChainResult
    referee: ReferenceGeometry
    geometry_scores: ReferenceGeometryScores

    @property
    def scorecard(self) -> Any:
        """Return the scorecard whose reference fields have been resolved."""

        return self.chain.scorecard

    @property
    def usable_reference_slices(self) -> int:
        """Return the number of solved slices with an aligned usable reference."""

        return self.geometry_scores.usable_slice_count


def nearest_reference_indices(
    reference_time_s: np.ndarray,
    solve_time_s: np.ndarray,
    tolerance_s: float | None,
    *,
    error: type[Exception] = ReferenceParityError,
) -> np.ndarray:
    """Match solve times to the closest catalogue row within half a clock tick."""

    reference_time = np.asarray(reference_time_s, dtype=float)
    solve_time = np.asarray(solve_time_s, dtype=float)
    if reference_time.size == 0:
        return np.full(solve_time.shape, -1, dtype=int)
    if tolerance_s is None:
        spacing = np.diff(reference_time)
        spacing = spacing[np.isfinite(spacing) & (spacing > 0.0)]
        if spacing.size == 0:
            tolerance_s = 1.0e-9
        else:
            tolerance_s = 0.5001 * float(np.median(spacing)) + 1.0e-9
    if tolerance_s < 0.0:
        raise error("reference time tolerance must be non-negative")

    upper = np.searchsorted(reference_time, solve_time, side="left")
    upper = np.clip(upper, 0, reference_time.size - 1)
    lower = np.clip(upper - 1, 0, reference_time.size - 1)
    upper_distance = np.abs(reference_time[upper] - solve_time)
    lower_distance = np.abs(reference_time[lower] - solve_time)
    index = np.where(lower_distance <= upper_distance, lower, upper)
    distance = np.abs(reference_time[index] - solve_time)
    return np.where(np.isfinite(solve_time) & (distance <= tolerance_s), index, -1)


def boundary_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Return the shared closed-boundary separation, or NaN when unmeasurable."""

    first_points = np.asarray(first, dtype=float)
    second_points = np.asarray(second, dtype=float)
    if first_points.ndim != 2 or second_points.ndim != 2:
        return float("nan")
    first_points = first_points[valid_points(first_points)]
    second_points = second_points[valid_points(second_points)]
    separation = closed_boundary_separation_m(first_points, second_points)
    return float("nan") if separation is None else float(separation)


def finite_median(
    values: np.ndarray,
    name: str,
    *,
    failure_causes: np.ndarray | None = None,
    error: type[Exception] = ReferenceParityError,
) -> float:
    """Reduce a finite metric or refuse to manufacture a missing score."""

    if failure_causes is not None and np.any(np.asarray(failure_causes, dtype=str)):
        return float("nan")
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise error(f"no comparable slices provide {name}")
    return float(np.median(finite))


def finite_mean(
    values: np.ndarray,
    name: str,
    *,
    error: type[Exception] = ReferenceParityError,
) -> float:
    """Average a finite categorical metric or refuse an empty comparison."""

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise error(f"no comparable slices provide {name}")
    return float(np.mean(finite))


def compare_reference_geometry(
    time_s: np.ndarray,
    topology: TopologyLabels,
    referee: ReferenceGeometry,
    *,
    time_tolerance_s: float | None = None,
) -> ReferenceGeometryScores:
    """Compare completed topology labels with the nearest reference rows."""

    time = np.asarray(time_s, dtype=float)
    topology.validate(time.size)
    index = nearest_reference_indices(referee.time_s, time, time_tolerance_s)
    usable = index >= 0
    usable[usable] &= referee.usable[index[usable]]

    reference_time = np.full(time.shape, np.nan)
    axis_distance = np.full(time.shape, np.nan)
    lcfs_distance = np.full(time.shape, np.nan)
    x_point_distance = np.full(time.shape, np.nan)
    x_point_failure_cause = np.full(time.shape, "", dtype="U32")
    topology_agreement = np.full(time.shape, np.nan)
    solved_axis = np.asarray(topology.magnetic_axis_m, dtype=float)
    solved_lcfs = np.asarray(topology.lcfs_m, dtype=float)
    solved_x_point = np.asarray(topology.x_point_m, dtype=float)
    solved_diverted = np.asarray(topology.diverted, dtype=bool)

    for solve_row in np.flatnonzero(usable):
        reference_row = int(index[solve_row])
        reference_time[solve_row] = referee.time_s[reference_row]
        if valid_points(solved_axis[solve_row]):
            axis_distance[solve_row] = np.linalg.norm(
                solved_axis[solve_row] - referee.magnetic_axis_m[reference_row]
            )
        lcfs_distance[solve_row] = boundary_distance(
            solved_lcfs[solve_row], referee.lcfs_m[reference_row])
        reference_diverted = bool(referee.diverted[reference_row])
        topology_agreement[solve_row] = float(
            bool(solved_diverted[solve_row]) == reference_diverted
        )
        candidates = referee.x_points_m[reference_row]
        candidates = candidates[valid_points(candidates)]
        solved_x_point_valid = bool(valid_points(solved_x_point[solve_row]))
        if not solved_x_point_valid and candidates.size:
            x_point_failure_cause[solve_row] = "reconstruction-x-point-absent"
        elif solved_x_point_valid and not candidates.size:
            x_point_failure_cause[solve_row] = "referee-x-point-absent"
        elif not solved_diverted[solve_row] and not reference_diverted:
            x_point_distance[solve_row] = 0.0
        elif solved_diverted[solve_row] and reference_diverted:
            x_point_distance[solve_row] = float(
                np.min(np.linalg.norm(candidates - solved_x_point[solve_row], axis=1))
            )

    return ReferenceGeometryScores(
        reference_index=readonly_array(index, dtype=int),
        reference_time_s=readonly_array(reference_time),
        usable_reference=readonly_array(usable, dtype=bool),
        magnetic_axis_distance_m=readonly_array(axis_distance),
        lcfs_distance_m=readonly_array(lcfs_distance),
        x_point_distance_m=readonly_array(x_point_distance),
        x_point_distance_failure_cause=readonly_array(
            x_point_failure_cause, dtype=str
        ),
        topology_class_agreement=readonly_array(topology_agreement),
    )


def score_against_reference(
    result: ParityChainResult,
    referee: ReferenceGeometry,
    *,
    time_tolerance_s: float | None = None,
) -> RefereedParityResult:
    """Score a completed chain against a reference, refusing a different shot."""

    if int(result.scorecard.shot) != int(referee.shot):
        raise ReferenceParityError(
            f"scorecard shot {result.scorecard.shot} does not match "
            f"reference shot {referee.shot}"
        )
    geometry_scores = compare_reference_geometry(
        result.scorecard.time_s,
        result.topology,
        referee,
        time_tolerance_s=time_tolerance_s,
    )
    metrics = dict(result.scorecard.registered_metrics)
    metrics.update(geometry_scores.aggregates)
    scorecard = replace(result.scorecard, registered_metrics=metrics)
    chain = replace(result, scorecard=scorecard)
    return RefereedParityResult(chain, referee, geometry_scores)


__all__ = [
    "ReferenceGeometry",
    "ReferenceGeometryScores",
    "ReferenceParityError",
    "RefereedParityResult",
    "boundary_distance",
    "compare_reference_geometry",
    "finite_mean",
    "finite_median",
    "nearest_reference_indices",
    "readonly_array",
    "score_against_reference",
    "valid_points",
]