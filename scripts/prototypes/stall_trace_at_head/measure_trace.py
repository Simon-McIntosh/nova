"""Re-measure the MAST stall trace at the current head, with a matched mesh ladder.

The traced quantity is the production corroboration path's per-promotion
relative-sup fixed-point residual on the arm the August stall campaign studied
(MAST 21978/35, pure branch).  The solve policy is the production corroboration
policy carried by ``benchmarks.efit_forward_parity_slice``: Newton with 12 GMRES
strides, no warm-up, relaxation 0.5, step cap 10, criterion 1e-8.

Two axis counts are measured.  ``--grid-points`` unset reproduces the scored
33-point stride lattice (1089 grid nodes); ``--grid-points 65`` is the stored
fine lattice (4225 grid nodes).  The promotion ceiling is a diagnostic input;
the production budget is 12.

Run from the repository root with the shared environment interpreter.  The
script prints the imported module path and resolved working directory so a
reader can prove which tree produced the numbers.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import mast_response_carrier_warm as response_carrier
from benchmarks.efit_forward_parity_slice import (
    DECOMPOSITION_BANK,
    FIXED_POINT_CRITERION,
    GMRES_ITERATIONS,
    NEWTON_STEPS,
    RELAXATION,
    STEP_CAP,
    WARMUP_SWEEPS,
    _mast_case_from_selection,
    _passive_inclusive_case,
    select_slices_by_shot,
)
from benchmarks.label_seed_residual_field import _persisted_response_cache
from nova.equilibrium.fixed_point import FixedPointTerminationReason
from nova.equilibrium.solve_request import ExplicitSolveSeed, ForwardSolveRequest
from nova.imas.mast_solve_inputs import SHOT_STORE
from nova.jax.config import configure_dtypes

from contraction import tail_contraction


PRODUCTION_CRITERION = float(FIXED_POINT_CRITERION)
TRACE_SHOT = 21978

# The response carriers are content-addressed by semantic identity.  The store
# was rebuilt when the shared data directory was lost, and the byte digests in
# the 2026 committed receipt no longer match the rebuilt files, so the fail-closed
# cache loader is handed the receipt that was written with the rebuild.
CARRIER_STORE = Path("/work/projects/imas_gpu/nova/mast_frozen_six_response_carriers")
REBUILT_RECEIPT_DIR = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261121T205405910971-mast-known-state-carriers-rebuilt/logs/receipts"
)
# grid_points -> (carrier file name, rebuild receipt name)
# The response carrier is indexed by circuit, not by mesh node, so both lattice
# rungs read the same carrier and the same rebuild receipt.
TRACE_CARRIER = (
    "1d2c4a2b2f448ab8f1ae981031bbaf85fe4ee87f8ed9606fe6847d0fc9f1e994.npz",
    "stride-build.json",
)


def _promotion_residuals(result: Any) -> dict[str, list[float]]:
    """Return the per-promotion residual transition arrays as plain floats.

    The solver reports one residual per promotion for the active-set trip it
    last solved, not for the whole solve, so the trajectory is a window: the
    solve's own progression across trips is ``active_set_residuals``, one value
    per frozen-mask solve.  A reader comparing this window with another run's
    trace must compare slopes over a common number of promotions, never a
    promotion index across the two solves.
    """

    def _floats(name: str) -> list[float]:
        values = np.asarray(getattr(result, name), dtype=np.float64).reshape(-1)
        return [float(value) for value in values]

    before = _floats("inner_iteration_residuals_before")
    after = _floats("inner_iteration_residuals_after")
    attempted = int(np.asarray(result.attempted_newton_promotions))
    before = before[:attempted]
    after = after[:attempted]
    finite_after = [value for value in after if np.isfinite(value)]
    trajectory = [value for value in before[:1] if np.isfinite(value)]
    trajectory.extend(finite_after)
    return {
        "residuals_before": before,
        "residuals_after": after,
        "promotion_trajectory": trajectory,
    }


def _trajectory_record(result: Any) -> dict[str, Any]:
    """Return the report fields that carry the promotion trace and its scope.

    The scope travels with the numbers, because a later reader comparing two
    runs must know that this trace is one active-set trip's window rather than
    the whole solve.
    """
    residuals = _promotion_residuals(result)
    trajectory = residuals["promotion_trajectory"]
    return {
        "residuals_before": residuals["residuals_before"],
        "residuals_after": residuals["residuals_after"],
        "promotion_trajectory": trajectory,
        "trajectory_scope": "terminal_active_set_trip",
        "trajectory_promotions": max(len(trajectory) - 1, 0),
    }


def _solve_pure(
    profile: Any,
    seed: Any,
    target_current: float,
    *,
    carrier_identity: str,
    promotions: int,
) -> Any:
    request = ForwardSolveRequest.from_defaults(
        carrier_identity=carrier_identity,
        source_profile=profile.source,
        seed_policy=ExplicitSolveSeed(jnp.asarray(seed)),
        target_current=target_current,
        policy_overrides={
            "newton_steps": int(promotions),
            "gmres_iterations": GMRES_ITERATIONS,
            "warmup": WARMUP_SWEEPS,
            "relaxation": RELAXATION,
            "step_cap": STEP_CAP,
            "kernel_tolerance": PRODUCTION_CRITERION,
            "qualification_tolerance": PRODUCTION_CRITERION,
        },
    )
    receipt = profile.solve(request)
    receipt.equilibrium.flux.block_until_ready()
    return receipt


def _selected_row(shot: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    for row, qualification in select_slices_by_shot(DECOMPOSITION_BANK):
        if int(row["shot"]) == shot:
            return row, qualification
    raise RuntimeError(f"decomposition bank has no qualified forward slice for {shot}")


def measure(grid_points: Any, promotions: int) -> dict[str, Any]:
    started = perf_counter()
    configure_dtypes()
    if not jax_x64_enabled():
        raise RuntimeError("configure_dtypes did not enable float64")

    selected_row, qualification = _selected_row(TRACE_SHOT)
    case, context = _mast_case_from_selection(
        SHOT_STORE, selected_row, qualification, grid_points=grid_points
    )
    carrier_name, receipt_name = TRACE_CARRIER
    response_cache, _carrier_evidence = _persisted_response_cache(
        CARRIER_STORE / carrier_name, REBUILT_RECEIPT_DIR / receipt_name
    )
    passive_case, profile, _policy = _passive_inclusive_case(
        case, context, response_cache
    )
    seed = jnp.asarray(passive_case["state"])
    target_current = abs(float(passive_case["reference"]["plasma_current_a"]))
    print(
        f"STAGE prepared arm={TRACE_SHOT}/{selected_row['slice_index']} "
        f"grid={grid_points} elapsed={perf_counter() - started:.1f}s",
        flush=True,
    )
    solve_started = perf_counter()
    receipt = _solve_pure(
        profile,
        seed,
        target_current,
        carrier_identity=(
            f"mast:{TRACE_SHOT}:{selected_row['slice_index']}:"
            f"{response_carrier.SEMANTIC_RESPONSE_IDENTITY}"
        ),
        promotions=promotions,
    )
    solve_wall = perf_counter() - solve_started
    equilibrium = receipt.equilibrium
    print(
        f"STAGE solved arm={TRACE_SHOT}/{selected_row['slice_index']} "
        f"grid={grid_points} solve_wall={solve_wall:.1f}s "
        f"elapsed={perf_counter() - started:.1f}s",
        flush=True,
    )
    result = equilibrium.fixed_point
    reason_value = int(np.asarray(receipt.termination_reason))
    try:
        reason = FixedPointTerminationReason(reason_value).name.lower()
    except ValueError:
        reason = f"unknown_{reason_value}"
    terminal = float(np.asarray(equilibrium.fixed_point.residual))
    trajectory = _promotion_residuals(result)["promotion_trajectory"]
    report = {
        "arm": f"MAST {TRACE_SHOT}/{int(selected_row['slice_index'])} pure",
        "shot": TRACE_SHOT,
        "slice_index": int(selected_row["slice_index"]),
        "grid_points": grid_points,
        "grid_description": passive_case["mesh"]["kind"],
        "promotion_budget": int(promotions),
        "solve_wall_seconds": round(solve_wall, 3),
        "receipt_wall_seconds": float(getattr(receipt, "wall_seconds", float("nan"))),
        "compilation_cache_hit": bool(getattr(receipt, "compilation_cache_hit", False)),
        "production_budget": NEWTON_STEPS,
        "criterion": PRODUCTION_CRITERION,
        "attempted_promotions": int(np.asarray(result.attempted_newton_promotions)),
        "accepted_promotions": int(np.asarray(result.accepted_newton_promotions)),
        "converged": bool(np.asarray(receipt.qualified)),
        "termination_reason": reason,
        "terminal_residual": terminal,
        **_trajectory_record(result),
        "active_set_iterations": int(np.asarray(result.active_set_iterations)),
        "active_set_residuals": [
            float(value)
            for value in np.asarray(
                result.active_set_residuals, dtype=np.float64
            ).reshape(-1)
        ],
        "active_set_mask_differences": [
            int(value)
            for value in np.asarray(
                result.active_set_mask_differences, dtype=np.int64
            ).reshape(-1)
        ],
        "map_trace": [
            float(value)
            for value in np.asarray(result.trace, dtype=np.float64).reshape(-1)
            if np.isfinite(value)
        ],
        "q_tail_nine": tail_contraction(trajectory, 9),
        "q_full": tail_contraction(trajectory, max(len(trajectory) - 1, 1)),
        "q_final_fifty": tail_contraction(trajectory, 50),
        "reached_criterion": bool(terminal <= PRODUCTION_CRITERION),
        "reached_criterion_in_production_budget": bool(
            terminal <= PRODUCTION_CRITERION and promotions <= NEWTON_STEPS
        ),
    }

    # Every diagnostic below is optional: a failure in one must not cost the
    # solve's numbers, which were the only irreplaceable product of a run that
    # took hours to execute.  A failed field records its exception instead.
    errors: dict[str, str] = {}

    def optional(label: str, compute: object, default: object = None) -> object:
        try:
            return compute()  # type: ignore[operator]
        except Exception as error:  # noqa: BLE001
            errors[label] = f"{type(error).__name__}: {error}"
            return default

    shape = optional(
        "grid_shape",
        lambda: tuple(
            int(value) for value in profile.operator.connectivity_grid_axes()[2]
        ),
        (0, 0),
    )
    report["grid_nodes"] = int(shape[0]) * int(shape[1])
    report["grid_shape"] = list(shape)
    report["resolved_defaults"] = optional(
        "resolved_defaults",
        lambda: receipt.resolved_defaults.to_dict(),
    )
    report["map_trace"] = optional(
        "map_trace",
        lambda: [
            float(value)
            for value in np.asarray(result.trace, dtype=np.float64).reshape(-1)
            if np.isfinite(value)
        ],
        [],
    )
    report["field_errors"] = errors
    return report


def jax_x64_enabled() -> bool:
    return bool(jax.config.jax_enable_x64)


def _revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _write(out: Path, report: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def _provenance(report: dict[str, Any]) -> dict[str, Any]:
    report["revision"] = _revision()
    report["module_file"] = str(Path(__file__).resolve())
    report["cwd"] = str(Path.cwd())
    report["nova_module_file"] = str(Path(__import__("nova").__file__).resolve())
    return report


SUMMARY_KEYS = (
    "arm",
    "grid_nodes",
    "promotion_budget",
    "terminal_residual",
    "q_tail_nine",
    "q_final_fifty",
    "reached_criterion",
    "termination_reason",
)


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    return {key: report[key] for key in SUMMARY_KEYS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-points", type=int, default=None)
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="measure both rungs (stride and full) in one process",
    )
    parser.add_argument("--promotions", type=int, default=NEWTON_STEPS)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()

    if arguments.ladder:
        # Each rung is written as soon as it lands, so a failure on the fine
        # lattice still leaves the coarse measurement on disk.
        results: dict[str, Any] = {}
        for grid_points, suffix in ((None, "stride"), (65, "full")):
            out = arguments.out.with_name(f"{arguments.out.stem}-{suffix}.json")
            try:
                report = _provenance(measure(grid_points, arguments.promotions))
            except Exception as error:  # noqa: BLE001
                results[suffix] = {"error": f"{type(error).__name__}: {error}"}
                _write(out.with_suffix(".error.json"), results[suffix])
                continue
            _write(out, report)
            results[suffix] = _summary(report)
        print(json.dumps(results, indent=2, sort_keys=True))
        return

    report = _provenance(measure(arguments.grid_points, arguments.promotions))
    _write(arguments.out, report)
    print(json.dumps(_summary(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
