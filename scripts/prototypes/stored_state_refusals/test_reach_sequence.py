"""Assert the two conventions the reach sequence is built on.

The runner's own asserts test the JAX environment, so nothing reddened when the
displacement's index or sign, or the chain's rule about which state seeds the
next fraction, regressed. These tests pin both:

* the recorded coefficient is ``ff_prime_0`` at index 2 of the pressure-then-
  ff-prime frame, moved by ``-step``, and no other coefficient moves;
* a fraction is seeded from the last state that qualified, so a refused
  fraction leaves the seed where it was and the next fraction reuses it.
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for entry in (str(ROOT), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "STORED_STATE_REFUSALS_OUTPUT", tempfile.mkdtemp(prefix="reach-sequence-test-")
)
os.environ.setdefault(
    "STORED_STATE_REFUSALS_FIGURES", tempfile.mkdtemp(prefix="reach-sequence-test-")
)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from nova.jax.config import configure_dtypes  # noqa: E402

# Extended precision has to be on before any array is built, or the fixture's
# coefficients are captured in single precision and the comparison below fails
# for a reason that names nothing.
configure_dtypes()
assert jax.config.jax_enable_x64 is True

import run_reach_sequence  # noqa: E402
from records import profile_coefficients  # noqa: E402

RECORDED = [0.0, 0.0, -0.16737319484313604, 0.16737319484313604]


def _profile(coefficients):
    from nova.equilibrium.source import (
        DomainProfile,
        ForwardSource,
        PolynomialFluxFunction,
    )

    split = 2
    values = jnp.asarray(np.asarray(coefficients, dtype=float))
    return ForwardSource(
        core=DomainProfile(
            p_prime=PolynomialFluxFunction(values[:split]),
            ff_prime=PolynomialFluxFunction(values[split:]),
        )
    )


def _policy():
    return run_reach_sequence._tightened(
        _Policy(newton_steps=10, active_set_steps=16, kernel_tolerance=1e-8)
    )


def test_the_displacement_moves_the_recorded_coefficient_by_minus_step():
    source = _profile(RECORDED)
    step = run_reach_sequence.DISPLACEMENT_SIZE
    moved = run_reach_sequence._displaced_source(source, step)
    before = np.asarray(profile_coefficients(source), dtype=float)
    after = np.asarray(profile_coefficients(moved), dtype=float)
    assert after[run_reach_sequence.DISPLACEMENT_INDEX] == pytest.approx(
        before[run_reach_sequence.DISPLACEMENT_INDEX] - step, rel=0, abs=1e-15
    )
    untouched = np.ones(before.size, dtype=bool)
    untouched[run_reach_sequence.DISPLACEMENT_INDEX] = False
    assert np.array_equal(after[untouched], before[untouched])


@dataclass(frozen=True)
class _Policy:
    newton_steps: int
    active_set_steps: int
    kernel_tolerance: float


@dataclass(frozen=True)
class _Stored:
    source_profile: object
    policy: object
    seed_policy: object = "stored flux map"


@dataclass
class _Taken:
    seeds: list = field(default_factory=list)
    qualified_flags: list = field(default_factory=list)


def test_each_fraction_is_seeded_from_the_last_state_that_qualified(
    tmp_path, monkeypatch
):
    """Refusals leave the seed alone; the next fraction reuses that state."""
    pattern = [True, True, True, False, False, True, True]
    taken = _Taken()

    def fake_arm(data, request, label, summary, **extra):
        yielded = pattern[len(taken.seeds)]
        taken.seeds.append(extra["seed"])
        taken.qualified_flags.append(extra["seed_qualified"])
        path = tmp_path / f"{label}.npz"
        np.savez(path, flux=np.zeros(4))
        return dict(qualified=yielded, terminal_flux=str(path))

    monkeypatch.setattr(run_reach_sequence, "_arm", fake_arm)
    monkeypatch.setattr(run_reach_sequence, "_arm_record", lambda label: {})
    monkeypatch.setattr(run_reach_sequence, "OUTPUT", tmp_path)

    stored = _Stored(source_profile=_profile(RECORDED), policy=_policy())
    summary = {"arms": {}}
    run_reach_sequence._fractions(
        {"name": "mastu"},
        stored,
        seed=np.zeros(4),
        seed_qualified=True,
        seed_origin="positive control",
        summary=summary,
        selected=None,
    )

    assert taken.seeds == [
        "positive control",
        "mastu-fraction-1-64 terminal state",
        "mastu-fraction-1-32 terminal state",
        "mastu-fraction-1-16 terminal state",
        "mastu-fraction-1-16 terminal state",
        "mastu-fraction-1-16 terminal state",
        "mastu-fraction-1-2 terminal state",
    ]
    assert taken.qualified_flags == [True] * 7
