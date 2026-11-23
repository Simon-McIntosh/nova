"""Measure which displaced states the forward solve reaches beside a stored state.

The section this runner serves asks three questions, all started from the
stored imas-efit flux map on the comparison's own case reader, fixture machine
and receipt mesh:

    mastu-stored-default       the stored coefficients under the default policy,
                               and the positive control continued from its
                               terminal state under the comparison's tightened
                               policy
    mastu-fraction-<f>         one solve per fraction f of the recorded
                               displacement of ``ff_prime_0``, run in the order
                               1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1, each seeded
                               from the last state that qualified and run under
                               the positive control's policy
    mastu-displaced-default    the negative control: the full displacement
                               under the default policy, seeded from the stored
                               flux map, in the fitted-current construction and
                               in the earlier harness construction that recorded
                               the refusal
    <case>-stored-default      TCV and ITER from the stored flux map under the
    <case>-stored-tightened    default policy and under the positive control's

Every arm is written as its own receipt as it lands, so an expiry loses at most
the running arm.  Run it through ``scripts/prototypes/stored_state_refusals/
submit.sh --runner run_reach_sequence.py``; it needs a GPU lane.  An optional
single argument selects arms by comma-separated label prefix or ``case`` name,
so a resumed job measures only what an expiry left unrun.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = (
    Path(os.environ["STORED_STATE_REFUSALS_OUTPUT"]).resolve()
    if "STORED_STATE_REFUSALS_OUTPUT" in os.environ
    else None
)
FIGURES = (
    Path(os.environ["STORED_STATE_REFUSALS_FIGURES"]).resolve()
    if "STORED_STATE_REFUSALS_FIGURES" in os.environ
    else None
)
if OUTPUT is not None and FIGURES is not None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    os.environ["NOVA_EFIT_COMPARISON_OUTPUT"] = str(OUTPUT / "comparison")
    os.environ["NOVA_EFIT_COMPARISON_FIGURES"] = str(OUTPUT / "comparison")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from nova.equilibrium.source import DomainProfile, PolynomialFluxFunction  # noqa: E402
from nova.equilibrium.solve_request import ExplicitSolveSeed  # noqa: E402
from nova.jax.config import configure_dtypes  # noqa: E402
from tests.test_magnetics_fit_efit_comparison import (  # noqa: E402
    _attempt,
    _fitted_current_binding,
    _problem,
    _read_case,
    _residual_fields,
    _write,
)

from records import mesh_record, profile_coefficients  # noqa: E402

QUALIFICATION = 1.0e-10
# The recorded displacement: ``ff_prime_0`` at index 2 of the pressure-then-
# ff-prime polynomial frame, moved across the frame by -1e-4 (the request's live
# coefficient of largest magnitude displaced by 1e-4 times max(|c|, 1)).  The
# section's fractions are fractions of this recorded displacement.
DISPLACEMENT_INDEX = 2
DISPLACEMENT_SIZE = 1.0e-4
DISPLACEMENT_SIGN = -1.0
FRACTIONS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
FRACTION_LABELS = ("1-64", "1-32", "1-16", "1-8", "1-4", "1-2", "1")
CASES = ("mastu", "tcv", "iter")


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _device_memory(device):
    stats = getattr(device, "memory_stats", None)
    if stats is None:
        return None
    return int(stats().get("bytes_limit", 0)) or None


def _axis_admission(data, flux):
    if flux is None:
        return dict(admitted=None, error="no terminal flux was returned")
    try:
        _, topology = data["profile"].operator.read(jax.numpy.asarray(flux))
    except (ValueError, RuntimeError) as error:
        return dict(admitted=False, error=type(error).__name__, message=str(error))
    return dict(
        admitted=True,
        magnetic_axis=[float(x) for x in np.asarray(topology.axis)],
        diverted=bool(topology.diverted),
    )


def _displaced_source(source, step):
    core = source.core
    pressure = np.asarray(core.p_prime.coefficients, dtype=float).copy()
    field = np.asarray(core.ff_prime.coefficients, dtype=float).copy()
    raw = np.r_[pressure, field]
    raw[DISPLACEMENT_INDEX] += DISPLACEMENT_SIGN * step
    split = pressure.size
    return replace(
        source,
        core=DomainProfile(
            p_prime=PolynomialFluxFunction(jax.numpy.asarray(raw[:split])),
            ff_prime=PolynomialFluxFunction(jax.numpy.asarray(raw[split:])),
        ),
    )


def _summary():
    path = OUTPUT / "measurement.json"
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except ValueError:
            pass
    return dict(qualification_tolerance=QUALIFICATION, arms={})


def _persist(summary):
    summary["source_revision"] = os.environ.get("SOURCE_REVISION")
    summary["measurement_module"] = str(
        ROOT / "tests/test_magnetics_fit_efit_comparison.py"
    )
    summary["working_directory"] = str(Path.cwd().resolve())
    summary["device"] = str(jax.devices()[0])
    summary["device_memory_bytes"] = _device_memory(jax.devices()[0])
    _write(OUTPUT / "measurement.json", summary)


def _arm(data, request, label, summary, **extra):
    started = perf_counter()
    # A reused carrier would otherwise report the previous arm's terminal state
    # for a refusal that wrote none of its own.
    data.pop("terminal_flux", None)
    data.pop("terminal_residual", None)
    record = dict(label=label, case=data["name"], **extra)
    try:
        receipt = _attempt(data, request, label)
    except Exception as error:  # scaffolding failure, not a solve outcome
        record.update(
            failed_before_record=True,
            error=f"{error.__class__.__name__}: {error}",
            traceback=traceback.format_exc(),
            wall_seconds=perf_counter() - started,
        )
        _write(OUTPUT / f"{label}.json", record)
        summary["arms"][label] = record
        _persist(summary)
        return record
    flux = data.get("terminal_flux")
    record.update(
        policy=request.policy.to_dict(),
        resolved_policy=(
            receipt.resolved_defaults.policy.to_dict() if receipt is not None else None
        ),
        route=request.policy.route,
        coefficients=profile_coefficients(request.source_profile).tolist(),
        seed_policy=type(request.seed_policy).__name__,
        mesh=mesh_record(data),
        device=str(jax.devices()[0]),
        qualified=bool(receipt is not None),
        converged=bool(data.get("terminal_converged")),
        termination_reason=data.get("terminal_termination_reason"),
        wall_seconds=perf_counter() - started,
        **_residual_fields(data.get("terminal_residual")),
        axis=_axis_admission(data, flux),
    )
    if flux is not None:
        path = OUTPUT / f"{label}-terminal-flux.npz"
        np.savez(path, flux=np.asarray(flux))
        record["terminal_flux"] = str(path)
    _write(OUTPUT / f"{label}.json", record)
    summary["arms"][label] = record
    _persist(summary)
    print(
        "ARM "
        + label
        + " "
        + json.dumps(
            {
                key: record[key]
                for key in (
                    "qualified",
                    "converged",
                    "residual",
                    "residual_state",
                    "termination_reason",
                )
            },
            default=str,
        ),
        flush=True,
    )
    return record


def _prepare(name, monkeypatch, *, fitted, summary=None):
    data = _problem(_read_case(name), monkeypatch)
    if not fitted:
        return data
    data = _fitted_current_binding(data)
    current = np.asarray(data["fitted_conductor_current"])
    data["request"] = replace(data["request"], current=current)
    data["profile"] = replace(
        data["profile"],
        operator=replace(data["profile"].operator, external_current=current),
    )
    return data


def _prepare_safe(name, monkeypatch, summary, *, fitted):
    try:
        return _prepare(name, monkeypatch, fitted=fitted)
    except Exception as error:  # scaffolding failure, not a solve outcome
        summary.setdefault("scaffolding", {})[f"{name}-fitted-{fitted}"] = (
            f"{error.__class__.__name__}: {error}\n{traceback.format_exc()}"
        )
        _persist(summary)
        print(
            "SCAFFOLDING_FAILURE "
            + name
            + " fitted="
            + str(fitted)
            + " "
            + type(error).__name__
            + ": "
            + str(error),
            flush=True,
        )
        return None


def _tightened(policy):
    return replace(
        policy,
        newton_steps=40,
        active_set_steps=64,
        kernel_tolerance=min(policy.kernel_tolerance, 1.0e-12),
    )


def _selected(argv):
    if not argv:
        return None
    return {token for token in argv[0].split(",") if token}


def _wanted(selected, *names):
    if selected is None:
        return True
    return any(name in selected for name in names)


def _arm_record(label):
    path = OUTPUT / f"{label}.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _positive_control(data, summary, selected):
    """Solve the stored coefficients, then continue them under the tight policy.

    Returns the seed state, whether that state qualified, and where it came
    from.  The section's sequence begins at the positive control, which is the
    qualified state a continuation of the stored-coefficient solve reaches; the
    stored-coefficient solve itself counts as reached by that control, so a
    qualified stored-coefficient arm is an acceptable start as well.
    """
    stored = data["request"]
    summary["stored_coefficients"] = summary.get("stored_coefficients", {})
    summary["stored_coefficients"]["mastu"] = profile_coefficients(
        stored.source_profile
    ).tolist()
    summary["mesh"] = mesh_record(data)
    summary["default_policy"] = stored.policy.to_dict()
    summary["tightened_policy"] = _tightened(stored.policy).to_dict()
    _persist(summary)
    state, origin, qualified = None, "stored flux map", False
    if _wanted(selected, "mastu", "mastu-stored-default"):
        record = _arm(
            data, stored, "mastu-stored-default", summary, seed="stored flux map"
        )
        if data.get("terminal_flux") is not None:
            state = np.asarray(data["terminal_flux"]).copy()
            qualified = bool(record.get("qualified"))
            origin = "mastu-stored-default terminal state"
    else:
        record = _arm_record("mastu-stored-default")
        path = OUTPUT / "mastu-stored-default-terminal-flux.npz"
        if path.is_file():
            state = np.load(path)["flux"]
            qualified = bool(record.get("qualified"))
            origin = "mastu-stored-default terminal state"
    if state is None:
        return None, False, origin, stored
    if _wanted(selected, "mastu", "mastu-positive-control"):
        control = _arm(
            data,
            replace(
                stored,
                policy=_tightened(stored.policy),
                seed_policy=ExplicitSolveSeed(state),
            ),
            "mastu-positive-control",
            summary,
            seed=origin,
            seed_residual=record.get("residual"),
            seed_qualified=qualified,
        )
        if control.get("terminal_flux"):
            return (
                np.load(control["terminal_flux"])["flux"],
                bool(control.get("qualified")),
                "mastu-positive-control terminal state",
                stored,
            )
        state, qualified = np.asarray(data.get("terminal_flux")).copy(), False
        origin = "mastu-positive-control terminal state"
        return state, qualified, origin, stored
    path = OUTPUT / "mastu-positive-control-terminal-flux.npz"
    if path.is_file():
        record = _arm_record("mastu-positive-control")
        return (
            np.load(path)["flux"],
            bool(record.get("qualified")),
            "mastu-positive-control terminal state",
            stored,
        )
    return state, qualified, origin, stored


def _fractions(data, stored, seed, seed_qualified, seed_origin, summary, selected):
    """Step out along the recorded coordinate, seeded from what last qualified."""
    state = seed
    qualified = seed_qualified
    origin = seed_origin
    for fraction, label in zip(FRACTIONS, FRACTION_LABELS):
        arm_label = f"mastu-fraction-{label}"
        if not _wanted(selected, "mastu", arm_label):
            record = _arm_record(arm_label)
            path = OUTPUT / f"{arm_label}-terminal-flux.npz"
            if record.get("qualified") and path.is_file():
                state = np.load(path)["flux"]
                qualified = True
                origin = f"{arm_label} terminal state"
            continue
        source = _displaced_source(stored.source_profile, fraction * DISPLACEMENT_SIZE)
        seed_policy = (
            ExplicitSolveSeed(np.asarray(state))
            if state is not None
            else stored.seed_policy
        )
        value = float(profile_coefficients(source).tolist()[DISPLACEMENT_INDEX])
        record = _arm(
            data,
            replace(
                stored,
                source_profile=source,
                policy=_tightened(stored.policy),
                seed_policy=seed_policy,
            ),
            arm_label,
            summary,
            fraction=fraction,
            displacement=DISPLACEMENT_SIGN * fraction * DISPLACEMENT_SIZE,
            displaced_value=value,
            seed=origin,
            seed_qualified=qualified,
        )
        if record.get("qualified") and record.get("terminal_flux"):
            state = np.load(record["terminal_flux"])["flux"]
            qualified = True
            origin = f"{arm_label} terminal state"


def _negative_controls(monkeypatch, summary, selected):
    """The full displacement under the default policy, in both constructions."""
    for label, fitted in (
        ("mastu-displaced-default", True),
        ("mastu-displaced-default-harness", False),
    ):
        if not _wanted(selected, "mastu", label):
            continue
        data = _prepare_safe("mastu", monkeypatch, summary, fitted=fitted)
        if data is None:
            continue
        stored = data["request"]
        source = _displaced_source(stored.source_profile, DISPLACEMENT_SIZE)
        _arm(
            data,
            replace(stored, source_profile=source),
            label,
            summary,
            seed="stored flux map",
            construction="fitted currents" if fitted else "earlier harness currents",
            displaced_value=float(
                profile_coefficients(source).tolist()[DISPLACEMENT_INDEX]
            ),
        )


def _stored_routes(monkeypatch, summary, selected):
    for case in ("tcv", "iter"):
        for suffix, policy_of in (
            ("default", lambda policy: policy),
            ("tightened", _tightened),
        ):
            label = f"{case}-stored-{suffix}"
            if not _wanted(selected, case, label):
                continue
            data = _prepare_safe(case, monkeypatch, summary, fitted=True)
            if data is None:
                continue
            stored = data["request"]
            summary.setdefault("stored_coefficients", {})[case] = profile_coefficients(
                stored.source_profile
            ).tolist()
            summary.setdefault("meshes", {})[case] = mesh_record(data)
            _persist(summary)
            _arm(
                data,
                replace(stored, policy=policy_of(stored.policy)),
                label,
                summary,
                seed="stored flux map",
            )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if OUTPUT is None or FIGURES is None:
        raise SystemExit(
            "STORED_STATE_REFUSALS_OUTPUT and STORED_STATE_REFUSALS_FIGURES must "
            "name this job's output directories"
        )
    configure_dtypes()
    assert jax.config.jax_enable_x64 is True
    assert jax.default_backend() == "gpu", "the reach measurement needs a GPU lane"
    monkeypatch = pytest.MonkeyPatch()
    selected = _selected(argv)
    summary = _summary()
    summary["started"] = True
    _persist(summary)

    mastu = _prepare_safe("mastu", monkeypatch, summary, fitted=True)
    if mastu is not None:
        try:
            seed, seed_qualified, seed_origin, stored = _positive_control(
                mastu, summary, selected
            )
            _fractions(
                mastu, stored, seed, seed_qualified, seed_origin, summary, selected
            )
        except Exception as error:  # scaffolding failure, not a solve outcome
            summary.setdefault("scaffolding", {})["mastu-sequence"] = (
                f"{error.__class__.__name__}: {error}\n{traceback.format_exc()}"
            )
            _persist(summary)
            print(
                "SCAFFOLDING_FAILURE mastu-sequence",
                type(error).__name__,
                str(error),
                flush=True,
            )
        del mastu
    _negative_controls(monkeypatch, summary, selected)
    _stored_routes(monkeypatch, summary, selected)

    summary["finished"] = True
    _persist(summary)
    print("REACH_SEQUENCE_FINISHED", flush=True)


if __name__ == "__main__":
    main()
