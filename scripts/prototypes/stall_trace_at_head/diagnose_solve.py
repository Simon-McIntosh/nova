"""Locate where the pure-arm solve stalls, with a traceback dump after a bound.

The ladder job prepared its arm in 22 s and then wrote nothing for the rest of
an hour while the node it ran on stayed nearly idle, so the process is blocked
rather than computing. This probe repeats the same preparation one stage at a
time, printing before and after every call that could block, and arms a
``faulthandler`` dump so a stall names the frame it is sitting in instead of
being inferred from a missing line.

Run from the repository root with the traceback bound as the first argument:

    python diagnose_solve.py 150
"""

from __future__ import annotations

import faulthandler
import sys
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import mast_response_carrier_warm as response_carrier
from benchmarks.efit_forward_parity_slice import (
    DECOMPOSITION_BANK,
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
from nova.equilibrium.solve_request import ExplicitSolveSeed, ForwardSolveRequest
from nova.imas.mast_solve_inputs import SHOT_STORE
from nova.jax.config import configure_dtypes

from measure_trace import CARRIER_STORE, GRID_CARRIERS, REBUILT_RECEIPT_DIR, TRACE_SHOT


def stage(label: str, started: float) -> None:
    print(f"PROBE {label} t={perf_counter() - started:.1f}s", flush=True)


def main() -> None:
    bound = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    faulthandler.dump_traceback_later(bound, exit=True)
    started = perf_counter()

    configure_dtypes()
    print(f"PROBE x64={jax.config.jax_enable_x64} devices={jax.devices()}", flush=True)

    row = None
    for candidate, qualification in select_slices_by_shot(DECOMPOSITION_BANK):
        if int(candidate["shot"]) == TRACE_SHOT:
            row = (candidate, qualification)
            break
    if row is None:
        raise SystemExit("no banked slice")
    selected_row, qualification = row
    stage("selected", started)

    case, context = _mast_case_from_selection(
        SHOT_STORE, selected_row, qualification, grid_points=None
    )
    stage("case", started)

    carrier_name, receipt_name = GRID_CARRIERS[None]
    response_cache, _evidence = _persisted_response_cache(
        CARRIER_STORE / carrier_name, REBUILT_RECEIPT_DIR / receipt_name
    )
    stage("carrier", started)

    passive_case, profile, _policy = _passive_inclusive_case(
        case, context, response_cache
    )
    stage("profile", started)

    seed = jnp.asarray(passive_case["state"])
    target_current = abs(float(passive_case["reference"]["plasma_current_a"]))
    request = ForwardSolveRequest.from_defaults(
        carrier_identity=(
            f"mast:{TRACE_SHOT}:{selected_row['slice_index']}:"
            f"{response_carrier.SEMANTIC_RESPONSE_IDENTITY}"
        ),
        source_profile=profile.source,
        seed_policy=ExplicitSolveSeed(jnp.asarray(seed)),
        target_current=target_current,
        policy_overrides={
            "newton_steps": 1,
            "gmres_iterations": GMRES_ITERATIONS,
            "warmup": WARMUP_SWEEPS,
            "relaxation": RELAXATION,
            "step_cap": STEP_CAP,
            "kernel_tolerance": 1.0e-8,
            "qualification_tolerance": 1.0e-8,
        },
    )
    stage("request", started)

    print("PROBE solve entering", flush=True)
    receipt = profile.solve(request)
    stage("solve returned", started)

    equilibrium = receipt.equilibrium
    stage("equilibrium read", started)

    flux = equilibrium.flux.block_until_ready()
    stage("flux ready", started)

    result = equilibrium.fixed_point
    print(
        "PROBE residual={!r} attempted={} accepted={} reason={} flux_max={!r}".format(
            float(np.asarray(result.residual)),
            int(np.asarray(result.attempted_newton_promotions)),
            int(np.asarray(result.accepted_newton_promotions)),
            np.asarray(receipt.termination_reason),
            float(np.asarray(flux).max()),
        ),
        flush=True,
    )
    print(f"PROBE budget_production={NEWTON_STEPS}", flush=True)
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()