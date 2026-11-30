"""Measure what sets the fit-inside-the-iteration pass count.

Every pass of :class:`nova.equilibrium.flux_iteration.FluxIterationFit` reports
the flux change it laid down; this script keeps the held map and the step behind
each pass, so the walk itself is the instrument. Three quantities are read from
one run: the per-pass contraction, the slowest mode of the iteration map (a
power iteration on the map's Jacobian-vector product, at the held map and
coefficient set the last pass fitted), and the condition number of the
least-squares solve each pass takes.

A candidate rate limiter is ruled in or out by re-running the same case with one
knob moved -- the fraction of the cycle the step is built from, the number of
precedent steps the mixture reads, or the ridge on its Gram solve -- and
comparing the contraction and the pass count against the default walk. The case
construction is the one the known-state and stored-case record already uses, so
no second construction of either is introduced here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

_HERE = Path(__file__).resolve().parent


def _run_module():
    spec = importlib.util.spec_from_file_location("fit_inside_run", _HERE / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(name, workdir):
    run = _run_module()
    factory = run._Factory(workdir)
    if name in run.KNOWN:
        return run._known_case(name, factory)
    if name in run.STORED:
        return run._stored_case(run.STORED[name])
    raise ValueError(f"unknown case {name}")


def _fitter(case):
    from nova.equilibrium.flux_iteration import FluxIterationFit

    return FluxIterationFit(
        case["profile"],
        case["magnetics"],
        case["rows"],
        coefficient_basis=case["basis"],
        conductor_response=case.get("conductor_response"),
        conductor_names=case.get("conductor_names"),
        prescribed_current=case.get("prescribed_current"),
    )


def _span(case):
    topology = case.get("generated_topology")
    if topology is not None:
        return abs(float(topology.flux_span))
    flux = np.asarray(case["initial_flux"], dtype=np.float64)
    return abs(float(np.max(flux) - np.min(flux)))


def _target_weight(case, scale):
    measurement = case["measurement"]
    mask = np.asarray(measurement.mask, dtype=bool)
    target = np.r_[
        np.where(mask, np.asarray(measurement.signature), 0.0),
        np.asarray(measurement.plasma_current),
    ]
    weight = np.r_[np.asarray(measurement.weight), 1.0 / scale]
    if getattr(case, "get", None) and case.get("conductor_response") is not None:
        target = np.r_[target, np.asarray(measurement.conductor_current)]
        weight = np.r_[weight, 1.0 / np.asarray(measurement.conductor_scale)]
    return target, weight


class _Trace:
    """Hold the map and the step behind every pass."""

    def __init__(self, verbose=False):
        self.passes = []
        self.started = perf_counter()
        self.verbose = verbose

    def __call__(self, index, before, step, after, history):
        self.passes.append(
            dict(
                index=int(index),
                before=before.copy(),
                step=step.copy(),
                after=after.copy(),
                history=int(history),
                wall=perf_counter() - self.started,
            )
        )
        if self.verbose:
            print(
                "PASS "
                + json.dumps(
                    dict(
                        index=int(index),
                        step=float(np.max(np.abs(step))),
                        history=int(history),
                        wall=perf_counter() - self.started,
                    )
                ),
                flush=True,
            )


def _contraction(updates, start=0):
    values = np.asarray(updates, dtype=np.float64)
    window = values[start:]
    keep = (window > 0.0) & np.isfinite(window)
    if keep.sum() < 2:
        return None
    index = np.arange(window.size)[keep]
    slope, _ = np.polyfit(index, np.log(window[keep]), 1)
    return float(np.exp(slope))


def _ratios(updates):
    values = np.asarray(updates, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (values[1:] / values[:-1]).tolist()


def _slowest_observed_mode(trace, scale, core):
    """Return the dominant spatial mode of the late steps and its separation."""
    late = trace.passes[-10:]
    step = np.column_stack([item["step"] for item in late]) / scale
    if step.shape[1] < 2:
        return None
    u, s, _ = np.linalg.svd(step, full_matrices=False)
    vector = np.abs(u[:, 0])
    energy = float((vector**2).sum())
    row = dict(
        singular_values=(s / s[0]).tolist(),
        peak_index=int(np.argmax(vector)),
        peak_share=float(vector.max() ** 2 / energy),
    )
    if core is not None and core.size == vector.size:
        row["energy_in_core"] = float((vector[core] ** 2).sum() / energy)
    return row


class _OnePassMap:
    """One unmixed coupled pass from a held map at a fixed coefficient set.

    The walk mixes over its history, so its map is not autonomous; this is the
    pass that the mixing accelerates, built from one row fit and one step of
    ``fraction`` of the cycle, and its Jacobian-vector product is what the power
    iteration reads.
    """

    def __init__(self, fitter, coefficients, target, weight, rcond, fraction, max_step):
        self.fitter = fitter
        self.coefficients = coefficients
        self.target = target
        self.weight = weight
        self.rcond = rcond
        self.fraction = fraction
        self.max_step = max_step

    def __call__(self, flux):
        fitted = self.fitter._fit_rows(
            self.coefficients,
            flux,
            self.target,
            self.weight,
            self.rcond,
            self.max_step,
        )
        mapped = self.fitter._cycle(fitted.coefficients, flux)
        return flux + self.fraction * (mapped - flux)


def _power_iteration(fitter, coefficients, flux, target, weight, rcond, steps):
    """Return the dominant eigenvalue of the one-pass map's Jacobian."""
    one = _OnePassMap(fitter, coefficients, target, weight, rcond, 0.5, 1.0)
    base = one(flux)
    rng = np.random.default_rng(7)
    vector = rng.standard_normal(flux.size)
    vector /= np.linalg.norm(vector)
    factor = None
    for _ in range(steps):
        epsilon = 1.0e-7 * max(float(np.max(np.abs(vector))), 1.0)
        product = (one(flux + epsilon * vector) - base) / epsilon
        norm = float(np.linalg.norm(product))
        if not np.isfinite(norm) or norm == 0.0:
            return dict(error="the Jacobian-vector product vanished")
        factor = norm
        vector = product / norm
    absolute = np.abs(vector)
    return dict(
        factor=float(factor),
        vector=vector.tolist(),
        peak_index=int(np.argmax(absolute)),
        peak_share=float(absolute.max() ** 2 / (absolute**2).sum()),
    )


def _run(case, args, label, knob):
    fitter = _fitter(case)
    trace = _Trace(args.verbose)
    span = _span(case)
    target, weight = _target_weight(case, case["plasma_current"])
    kwargs = dict(
        plasma_current_scale=case["plasma_current"],
        max_passes=args.passes,
        flux_tolerance=args.tolerance,
        max_update=args.max_update,
        relaxation=args.relaxation,
        step_rule="coupled",
        mixing_fraction=float(knob.get("mixing_fraction", 0.5)),
        mixing_fraction_late=knob.get("mixing_fraction_late"),
        mixing_switch=knob.get("mixing_switch"),
        history_depth=knob.get("history_depth"),
        mixing_ridge=float(knob.get("mixing_ridge", 1.0e-10)),
        on_pass_flux=trace,
    )
    started = perf_counter()
    receipt = fitter.fit(case["measurement"], case["initial_flux"], **kwargs)
    wall = perf_counter() - started
    update = [float(np.max(np.abs(item["step"])) / span) for item in trace.passes]
    spectrum = np.asarray(receipt.singular_values, dtype=np.float64)
    positive = spectrum[spectrum > 0.0]
    row = dict(
        case=case["name"],
        label=label,
        knob=knob,
        converged=bool(receipt.converged),
        passes=len(receipt.passes),
        wall_seconds=wall,
        wall_per_pass=wall / max(len(receipt.passes), 1),
        span=span,
        pass_update=update,
        pass_misfit=[item.misfit for item in receipt.passes],
        pass_fraction=[item.fraction for item in receipt.passes],
        pass_trials=[item.trials for item in receipt.passes],
        contraction=_contraction(update, start=max(0, len(update) // 4)),
        contraction_late=_contraction(update, start=max(0, len(update) - 15)),
        update_ratios=_ratios(update),
        condition_number=float(positive.max() / positive.min())
        if positive.size
        else None,
        singular_values=spectrum.tolist(),
        terminal_update=receipt.last_flux_update,
        terminal_misfit=receipt.terminal_misfit,
        terminal_flux=np.asarray(receipt.terminal_state.flux).tolist(),
        device=str(receipt.device),
        flux_evaluations=receipt.flux_evaluations,
        sensor_evaluations=receipt.sensor_evaluations,
        axis_lost_pass=receipt.axis_lost_pass,
        rejected_pass=receipt.rejected_pass,
        rejected_message=receipt.rejected_message,
        stalled_pass=receipt.stalled_pass,
        stalled_message=receipt.stalled_message,
    )
    if (args.java or knob.get("java")) and trace.passes:
        coefficients = np.asarray(receipt.passes[-1].coefficients, dtype=np.float64)
        try:
            row["one_pass_map"] = _power_iteration(
                fitter,
                coefficients,
                trace.passes[-1]["after"],
                target,
                weight,
                args.rcond,
                steps=int(knob.get("java", args.java)),
            )
        except Exception as error:
            row["one_pass_map"] = dict(error=f"{type(error).__name__}: {error}")
        core = np.asarray(case.get("core", np.zeros(0)), dtype=bool)
        mode = _slowest_observed_mode(trace, span, core)
        if mode is not None:
            row["observed_mode"] = mode
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="solovev")
    parser.add_argument("--output", required=True)
    parser.add_argument("--passes", type=int, default=96)
    parser.add_argument("--tolerance", type=float, default=1.0e-10)
    parser.add_argument("--relaxation", type=float, default=1.0)
    parser.add_argument("--max-update", type=float, default=1.0)
    parser.add_argument("--rcond", type=float, default=1.0e-8)
    parser.add_argument("--java", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--warm-passes", type=int, default=0)
    parser.add_argument(
        "--knobs",
        default='{"default": {}}',
        help="JSON object mapping a label to the knobs that label moves",
    )
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # the two case studies resolve their evidence and figure roots from these
    os.environ["NOVA_MAGNETICS_FIT_FIGURES"] = str(output / "figures" / "known-states")
    os.environ["NOVA_EFIT_COMPARISON_FIGURES"] = str(
        output / "figures" / "stored-cases"
    )
    os.environ["NOVA_MAGNETICS_FIT_EVIDENCE"] = str(output / "known-state-evidence")
    os.environ["NOVA_EFIT_COMPARISON_OUTPUT"] = str(output / "stored-case-evidence")
    import jax

    from nova.jax.config import configure_dtypes

    configure_dtypes()
    assert jax.config.jax_enable_x64 is True
    knobs = json.loads(args.knobs)
    print(
        "RUN_HEADER "
        + json.dumps(
            dict(
                device=str(jax.devices()[0]),
                backend=str(jax.default_backend()),
                x64=bool(jax.config.jax_enable_x64),
                module=__file__,
                cwd=os.getcwd(),
                cases=args.cases,
                knobs=knobs,
            )
        ),
        flush=True,
    )
    rows = []
    for name in [item for item in args.cases.split(",") if item]:
        case = _case(name, output / "case-evidence")
        if args.warm_passes:
            # a warm start is the same state with the branch question already
            # answered, so a knob can be compared on the rate alone
            warm_args = argparse.Namespace(**vars(args))
            warm_args.passes = args.warm_passes
            warm_args.verbose = False
            warm = _run(case, warm_args, "warmup", {})
            case = dict(case)
            case["initial_flux"] = np.asarray(warm.pop("terminal_flux"))
            warm["case_wall_seconds"] = warm["wall_seconds"]
            rows.append(warm)
            (output / f"{name}-warmup.json").write_text(json.dumps(warm, indent=2))
            print("WARMUP " + json.dumps({k: v for k, v in warm.items() if k != "terminal_flux"}), flush=True)
        for label, knob in knobs.items():
            started = perf_counter()
            try:
                row = _run(case, args, label, knob)
            except Exception as error:
                row = dict(
                    case=name,
                    label=label,
                    knob=knob,
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(),
                )
            row["case_wall_seconds"] = perf_counter() - started
            rows.append(row)
            (output / f"{name}-{label}.json").write_text(json.dumps(row, indent=2))
            compact = {k: v for k, v in row.items() if k != "observed_mode"}
            print("RESULT " + json.dumps(compact), flush=True)
    (output / "table.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())