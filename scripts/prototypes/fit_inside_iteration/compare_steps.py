"""Compare a fit's default mixing step with a committed reference implementation.

Case construction and contour painters belong to ``run.py``. Each arm starts
at the same field and writes its receipt before the next arm starts. The step
trace distinguishes the cycle residual used for stopping from the displacement
the mixer actually applies; equality at the relative cap identifies clipping.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import run as study


def _reference(path):
    spec = importlib.util.spec_from_file_location("reference_flux_iteration", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.FluxIterationFit


def measure(case, fitter_class, args, label, knobs=None):
    fitter = fitter_class(
        case["profile"],
        case["magnetics"],
        case["rows"],
        coefficient_basis=case["basis"],
        conductor_response=case.get("conductor_response"),
        conductor_names=case.get("conductor_names"),
        prescribed_current=case.get("prescribed_current"),
    )
    topology = fitter.profile.operator.read(case["initial_flux"])[1]
    span = abs(float(topology.flux_span))
    trace = []
    start = perf_counter()

    def residual(index, misfit, update):
        trace.append(dict(index=index, misfit=misfit, residual=update))

    def displacement(index, before, step, after, history):
        travel = float(np.max(np.abs(step))) / span
        row = trace[-1]
        row.update(travel=travel, wall=perf_counter() - start)
        row["at_relative_cap"] = bool(
            row["residual"] > 0.0
            and np.isclose(travel / row["residual"], 1.0, rtol=1e-5, atol=0.0)
        )
        print("PASS " + json.dumps(dict(case=args.cases, arm=label, **row)), flush=True)

    receipt = fitter.fit(
        case["measurement"],
        case["initial_flux"],
        plasma_current_scale=float(
            case["data"]["plasma_current_scale"]
            if "data" in case
            else case["plasma_current"]
        ),
        max_passes=args.max_passes,
        flux_tolerance=args.flux_tolerance,
        on_pass=residual,
        on_pass_flux=displacement,
        **({} if knobs is None else knobs),
    )
    row = study._fit_summary(receipt)
    row.update(
        arm=label,
        case=args.cases,
        device=receipt.device,
        trace=trace,
        wall_per_pass=receipt.wall_seconds / max(1, len(receipt.passes)),
        terminal_misfit=receipt.terminal_misfit,
        axis_lost_pass=receipt.axis_lost_pass,
        topology_error=receipt.topology_error,
        clipped_passes=sum(item["at_relative_cap"] for item in trace),
    )
    if "generated_flux" in case:
        flux = np.asarray(receipt.terminal_state.flux)
        count = case["cells"]
        row["flux_error_over_span"] = float(
            np.max(np.abs(flux[:count] - case["generated_flux"][:count])[case["core"]])
            / abs(float(case["generated_topology"].flux_span))
        )
        row["bands_met"] = bool(
            row["flux_error_over_span"] <= 1e-6 and receipt.terminal_misfit <= 1e-8
        )
    output = Path(args.output)
    study._write(output / f"{args.cases}-{label}.json", row)
    print(
        "ARM_RESULT " + json.dumps({k: v for k, v in row.items() if k != "trace"}),
        flush=True,
    )
    if label == "default":
        if "data" in case:
            from tests import test_magnetics_fit_efit_comparison as stored

            case["data"]["terminal_residual"] = receipt.terminal_misfit
            stored._panel(
                case["data"], receipt.converged, flux=receipt.terminal_state.flux
            )
        else:
            from tests.magnetics_fit_harness import _draw_recovery_panels

            shim = SimpleNamespace(
                forward=SimpleNamespace(terminal_state=receipt.terminal_state)
            )
            _draw_recovery_panels(case["name"], case["figure"], shim)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--figures", required=True)
    parser.add_argument("--max-passes", type=int, default=500)
    parser.add_argument("--flux-tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    from nova.jax.config import configure_dtypes

    configure_dtypes()
    import jax
    from nova.equilibrium.flux_iteration import FluxIterationFit

    assert jax.config.jax_enable_x64
    output = Path(args.output)
    figures = Path(args.figures)
    os.environ["NOVA_MAGNETICS_FIT_FIGURES"] = str(figures / "known-states")
    os.environ["NOVA_EFIT_COMPARISON_FIGURES"] = str(figures / "stored-cases")
    os.environ["NOVA_MAGNETICS_FIT_EVIDENCE"] = str(output / "known-state-evidence")
    os.environ["NOVA_EFIT_COMPARISON_OUTPUT"] = str(output / "stored-case-evidence")
    print(
        "HEADER "
        + json.dumps(
            dict(
                device=str(jax.devices()[0]),
                x64=True,
                module=sys.modules[FluxIterationFit.__module__].__file__,
                cwd=os.getcwd(),
            )
        ),
        flush=True,
    )
    factory = study._Factory(output / "known-state-evidence")
    names = args.cases.split(",")
    arms = json.loads(os.environ.get("FIT_KNOBS", "{}"))
    for name in names:
        args.cases = name
        case = (
            study._known_case(name, factory)
            if name in study.KNOWN
            else study._stored_case(study.STORED[name])
        )
        for label in os.environ.get("FIT_ARMS", "default,reverted").split(","):
            if name == "iter-stored" and label == "reverted":
                continue
            cls = (
                _reference(os.environ["FIT_REFERENCE_SOURCE"])
                if label == "reverted"
                else FluxIterationFit
            )
            measure(case, cls, args, label, arms.get(label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
