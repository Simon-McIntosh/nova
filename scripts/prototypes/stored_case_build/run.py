"""Measure the stored case's machine build, its cached read, and its first fit pass.

The stored MAST-U case pays one machine construction and then reads the
construction from the shared store on every later launch. This driver times each
phase in its own launch so a record can compare the cold build against the
cached read and against the first fit pass, without the fit's own cost folded
into the build's.

Every phase writes a JSON receipt and one line per measurement to stdout. The
driver reuses the stored-case construction of the fit-inside-iteration study
rather than re-deriving it here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))


def _receipt(machine) -> dict[str, object]:
    receipt = machine.cache_receipt
    # the caller resolves against the same root the store was written under
    assert receipt is not None, "machine was not requested through the cache"
    return {
        "store": receipt.store,
        "key": receipt.key,
        "hit": receipt.hit,
        "lock_wait_seconds": receipt.lock_wait_seconds,
        "load_seconds": receipt.load_seconds,
        "build_seconds": receipt.build_seconds,
        "store_seconds": receipt.store_seconds,
        "validation_seconds": receipt.validation_seconds,
        "arrays_verified": receipt.arrays_verified,
        "bytes_verified": receipt.bytes_verified,
        "bitwise_stored_precision": receipt.bitwise_stored_precision,
    }


def _stored_machine(name: str, cells: int):
    """Read or build the stored case machine without assembling the fit."""
    import pytest
    from tests import test_magnetics_fit_efit_comparison as study
    from tests import test_equilibrium_forward_reference as owner

    data = study._read_case(name)
    case = data["case"]
    patch = pytest.MonkeyPatch()
    with patch.context() as context:
        context.setattr(owner, "PULSE", data["name"])
        context.setattr(owner, "RUN", "stored-magnetics")
        context.setattr(owner, "DD_VERSION", "4.1.0")
        context.setattr(owner, "TIME_SLICE", data["reference_slice"])
        machine = owner.cached_machine(case, cells, passive=bool(case.passive))
    return machine


def _stored_fit_case(name: str):
    from scripts.prototypes.fit_inside_iteration.run import _stored_case

    return _stored_case(name)


def _first_fit_pass(case, max_passes: int, flux_tolerance: float) -> dict[str, object]:
    from nova.equilibrium.flux_iteration import FluxIterationFit

    first_pass: dict[str, object] = {}
    started = perf_counter()

    def record(_index, _misfit, _update):
        first_pass.setdefault("seconds", perf_counter() - started)

    fitter = FluxIterationFit(
        case["profile"],
        case["magnetics"],
        case["rows"],
        coefficient_basis=case["basis"],
        conductor_response=case["conductor_response"],
        conductor_names=case["conductor_names"],
        prescribed_current=case["prescribed_current"],
    )
    fitter.fit(
        case["measurement"],
        case["initial_flux"],
        plasma_current_scale=float(case["data"]["plasma_current_scale"]),
        on_pass=record,
        max_passes=max_passes,
        flux_tolerance=flux_tolerance,
        step_rule="coupled",
    )
    first_pass.setdefault("seconds", perf_counter() - started)
    return first_pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("cold", "warm", "first-fit"), required=True)
    parser.add_argument("--case", default="mastu")
    parser.add_argument("--cells", type=int, default=-300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-passes", type=int, default=1)
    parser.add_argument("--flux-tolerance", type=float, default=1.0e-10)
    args = parser.parse_args(argv)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["NOVA_EFIT_COMPARISON_OUTPUT"] = str(output / "stored-case-evidence")
    os.environ["NOVA_EFIT_COMPARISON_FIGURES"] = str(output / "figures")

    import jax

    from nova.jax.config import configure_dtypes

    configure_dtypes()
    print(
        "RUN_HEADER "
        + json.dumps(
            dict(
                device=str(jax.devices()[0]),
                backend=str(jax.default_backend()),
                x64=bool(jax.config.jax_enable_x64),
                machine_cache_root=os.environ.get("NOVA_MACHINE_CACHE_ROOT"),
                phase=args.phase,
                case=args.case,
            )
        ),
        flush=True,
    )

    phase_started = perf_counter()
    report: dict[str, object] = {
        "phase": args.phase,
        "case": args.case,
        "cells": args.cells,
    }
    started = perf_counter()
    if args.phase == "first-fit":
        case = _stored_fit_case(args.case)
        machine = case["data"]["machine"]
    else:
        case = None
        machine = _stored_machine(args.case, args.cells)
    report["machine_seconds"] = perf_counter() - started
    report["machine"] = _receipt(machine)
    print(
        "MACHINE_RECEIPT " + json.dumps(report["machine"], sort_keys=True),
        flush=True,
    )

    if args.phase == "first-fit":
        started = perf_counter()
        first = _first_fit_pass(case, args.max_passes, args.flux_tolerance)
        report["fit_seconds"] = perf_counter() - started
        report["first_pass_seconds"] = first["seconds"]
        print("FIRST_PASS seconds=%.6f" % first["seconds"], flush=True)

    report["phase_seconds"] = perf_counter() - phase_started
    path = output / f"{args.phase}-receipt.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("PHASE_RECEIPT " + str(path), flush=True)
    print("PHASE_WALL seconds=%.6f" % report["phase_seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
