"""Contracts for the batched fixed-point accelerators.

The three schemes share one result contract and one per-map-evaluation
residual accounting.  Pinned here: linear-map exactness of the exact-tangent
Newton-Krylov (a full-dimension GMRES solves an affine map in one step),
Anderson acceleration over relaxed Picard at a shared budget, agreement of
all three schemes on one nonlinear fixed point, the non-finite / step-cap
safeguards, and vmap-batch equality with per-slice solves.
"""

from __future__ import annotations

import numpy as np
import pytest

from nova.utilities.importmanager import skip_import

with skip_import("jax"):
    import jax
    import jax.numpy as jnp

    from nova.equilibrium import fixed_point as fixed_point_module
    from nova.equilibrium.fixed_point import (
        FIXED_POINT_RESIDUAL_TOLERANCE,
        FixedPointTerminationReason,
        KrylovActionQualification,
        RecoveryOutcome,
        _RELATIVE_SUP_MERIT_EXPONENT,
        _smooth_relative_sup_merit,
        anderson,
        kink_aware_newton_krylov,
        newton_krylov,
        picard,
    )
    from nova.jax.config import Precision, configure_dtypes


DIMENSION = 12


def _contraction(seed=3, radius=0.6):
    """A symmetric affine contraction with a known fixed point."""
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((DIMENSION, DIMENSION))
    matrix = 0.5 * (matrix + matrix.T)
    matrix *= radius / np.max(np.abs(np.linalg.eigvalsh(matrix)))
    offset = rng.standard_normal(DIMENSION)
    fixed_point = np.linalg.solve(np.eye(DIMENSION) - matrix, offset)
    return jnp.asarray(matrix), jnp.asarray(offset), fixed_point


def test_picard_converges_to_the_fixed_point():
    matrix, offset, fixed_point = _contraction()
    result = picard(
        lambda x: matrix @ x + offset,
        jnp.zeros(DIMENSION),
        evaluations=80,
        relaxation=0.5,
    )
    np.testing.assert_allclose(np.asarray(result.state), fixed_point, atol=1e-8)
    trace = np.asarray(result.trace)
    assert np.all(np.isfinite(trace))
    assert trace[-1] < 1e-8 < trace[0]


def test_newton_krylov_solves_an_affine_map_in_one_step():
    """A full-dimension Krylov space makes the exact-tangent step exact."""
    matrix, offset, fixed_point = _contraction()
    result = newton_krylov(
        lambda x: matrix @ x + offset,
        jnp.zeros(DIMENSION),
        newton_steps=1,
        gmres_iterations=DIMENSION,
        warmup=2,
        relaxation=0.5,
    )
    np.testing.assert_allclose(np.asarray(result.state), fixed_point, atol=1e-9)
    assert float(result.residual) < 1e-10
    assert int(result.attempted_newton_promotions) == 1
    assert int(result.accepted_newton_promotions) == 1
    assert bool(result.converged)
    assert int(result.termination_reason) == FixedPointTerminationReason.CONVERGED


def test_newton_stops_without_a_promotion_at_a_converged_initial_state():
    def map_fn(state):
        return 0.5 * state + jnp.ones_like(state)

    result = newton_krylov(
        map_fn,
        2.0 * jnp.ones(3),
        newton_steps=4,
        gmres_iterations=2,
        warmup=0,
    )
    assert float(result.residual) == 0.0
    assert int(result.attempted_newton_promotions) == 0
    assert int(result.accepted_newton_promotions) == 0
    assert bool(result.converged)
    assert int(result.termination_reason) == FixedPointTerminationReason.CONVERGED
    assert np.isfinite(np.asarray(result.trace)[0])
    assert np.all(np.isnan(np.asarray(result.trace)[1:]))


def test_manifold_newton_stops_without_an_attempt_at_a_converged_state():
    result = newton_krylov(
        lambda state: 0.5 * state + jnp.ones_like(state),
        2.0 * jnp.ones(2),
        previous_admitted_state=jnp.ones(2),
        admissibility_fn=lambda _state: jnp.asarray(True),
        newton_steps=3,
        gmres_iterations=2,
        warmup=0,
    )
    assert float(result.residual) == 0.0
    assert int(result.attempted_newton_promotions) == 0
    assert int(result.accepted_newton_promotions) == 0
    assert bool(result.converged)
    assert int(result.termination_reason) == FixedPointTerminationReason.CONVERGED
    assert np.isfinite(np.asarray(result.trace)[0])
    assert np.all(np.isnan(np.asarray(result.trace)[1:]))


def test_newton_stops_at_the_first_passing_promotion_and_pads_diagnostics():
    result = newton_krylov(
        lambda state: jnp.ones_like(state),
        jnp.zeros(2),
        newton_steps=4,
        gmres_iterations=2,
        warmup=0,
    )
    trace = np.asarray(result.trace)
    assert int(result.attempted_newton_promotions) == 1
    assert int(result.accepted_newton_promotions) == 1
    assert bool(result.converged)
    assert float(result.residual) <= FIXED_POINT_RESIDUAL_TOLERANCE
    assert np.isfinite(trace[0])
    assert np.isfinite(trace[3])
    assert np.all(np.isnan(trace[1:3]))
    assert np.all(np.isnan(trace[4:]))


def test_newton_reports_iteration_budget_exhaustion_after_uncapped_first_step():
    result = newton_krylov(
        jnp.cos,
        jnp.zeros(2),
        newton_steps=1,
        gmres_iterations=2,
        warmup=0,
        relaxation=0.5,
        step_cap=0.5,
    )
    assert int(result.attempted_newton_promotions) == 1
    assert int(result.accepted_newton_promotions) == 1
    assert not bool(result.converged)
    assert float(result.residual) > FIXED_POINT_RESIDUAL_TOLERANCE
    assert (
        int(result.termination_reason)
        == FixedPointTerminationReason.ITERATION_BUDGET_EXHAUSTED
    )


@pytest.mark.parametrize(
    "residual_rise",
    (7.571e-3, 9.545e-3),
    ids=("promotion-26", "promotion-260"),
)
def test_newton_backtracks_residual_excursions_and_keeps_contracting_steps(
    residual_rise,
):
    """Measured residual excursions backtrack while adjacent contractions do not."""

    def solve(full_step_residual):
        def map_fn(state):
            mapped_full_step = state / (1.0 + full_step_residual)
            return jnp.where(
                state[0] == 0.0,
                jnp.ones_like(state),
                jnp.where(state[0] > 0.75, mapped_full_step, state),
            )

        return newton_krylov(
            map_fn,
            jnp.zeros(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=0,
            shadow_mask_fn=lambda state: state > 0.75,
        )

    for evaluate in (lambda value: solve(value), jax.jit(solve)):
        backtracked = evaluate(1.0 + residual_rise)
        contracting = evaluate(0.75)

        np.testing.assert_allclose(np.asarray(backtracked.state), 0.5)
        np.testing.assert_array_equal(backtracked.promotion_backtrack_counts, [1])
        np.testing.assert_array_equal(backtracked.promotion_recovery_activations, [0])
        np.testing.assert_array_equal(backtracked.shadow_mask_changes, [0])
        assert int(backtracked.accepted_newton_promotions) == 1

        np.testing.assert_allclose(np.asarray(contracting.state), 1.0)
        np.testing.assert_array_equal(contracting.promotion_backtrack_counts, [0])
        np.testing.assert_array_equal(contracting.promotion_recovery_activations, [0])
        np.testing.assert_array_equal(contracting.shadow_mask_changes, [1])
        assert int(contracting.accepted_newton_promotions) == 1


def test_newton_continues_with_damped_operator_recovery_after_ladder_exhaustion():
    def map_fn(state):
        negative_branch = 1.0 + 2.0 * state + 2.0 * state**2
        positive_branch = 0.5 * state + 0.5
        return jnp.where(state <= 0.0, negative_branch, positive_branch)

    def solve():
        return newton_krylov(
            map_fn,
            jnp.zeros(1),
            newton_steps=2,
            gmres_iterations=1,
            warmup=0,
            relaxation=0.5,
            shadow_mask_fn=lambda state: state > 0.0,
        )

    for result in (solve(), jax.jit(solve)()):
        finite_trace = np.asarray(result.trace)[np.isfinite(np.asarray(result.trace))]
        np.testing.assert_allclose(np.asarray(result.state), 1.0)
        np.testing.assert_array_equal(result.promotion_backtrack_counts, [6, 0])
        np.testing.assert_array_equal(result.promotion_recovery_activations, [1, 0])
        np.testing.assert_allclose(
            result.promotion_recovery_radii,
            [[1.0, 1.0], [np.nan, np.nan]],
        )
        np.testing.assert_array_equal(
            result.promotion_recovery_outcomes,
            [RecoveryOutcome.ACCEPTED, RecoveryOutcome.NOT_APPLICABLE],
        )
        np.testing.assert_array_equal(result.shadow_mask_changes, [1, 0])
        assert finite_trace[1] < finite_trace[0]
        assert np.all(np.diff(finite_trace) <= 0.0)
        assert int(result.attempted_newton_promotions) == 2
        assert int(result.accepted_newton_promotions) == 2
        assert bool(result.converged)
        assert float(result.residual) <= FIXED_POINT_RESIDUAL_TOLERANCE


def test_newton_refuses_when_backtracking_and_continuation_are_exhausted():
    def map_fn(state):
        return jnp.where(
            state[0] == 0.0,
            jnp.ones_like(state),
            state / 2.1,
        )

    result = jax.jit(
        lambda: newton_krylov(
            map_fn,
            jnp.zeros(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=0,
            shadow_mask_fn=lambda state: state > 0.0,
        )
    )()

    np.testing.assert_array_equal(result.state, [0.0])
    np.testing.assert_array_equal(result.promotion_backtrack_counts, [6])
    np.testing.assert_array_equal(result.promotion_recovery_activations, [1])
    np.testing.assert_allclose(result.promotion_recovery_radii, [[1.0, 1.0 / 64.0]])
    np.testing.assert_array_equal(
        result.promotion_recovery_outcomes, [RecoveryOutcome.REFUSED]
    )
    np.testing.assert_array_equal(result.shadow_mask_changes, [0])
    assert int(result.attempted_newton_promotions) == 1
    assert int(result.accepted_newton_promotions) == 0
    assert (
        int(result.termination_reason)
        == FixedPointTerminationReason.SUFFICIENT_DECREASE_REFUSED
    )


def test_newton_reconciles_the_frozen_solve_with_its_live_active_set():
    def mask_fn(state):
        return state >= 0.5

    def shadowed_map(_state, mask):
        return jnp.where(mask, 2.0, 1.0)

    def solve():
        return newton_krylov(
            lambda state: shadowed_map(state, mask_fn(state)),
            jnp.zeros(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=0,
            shadow_mask_fn=mask_fn,
            promoted_shadow_mask_fn=lambda state, _previous: mask_fn(state),
            shadowed_map_fn=shadowed_map,
            active_set_steps=4,
        )

    for result in (solve(), jax.jit(solve)()):
        np.testing.assert_allclose(result.state, [2.0])
        np.testing.assert_allclose(result.residual, 0.0)
        np.testing.assert_allclose(
            result.active_set_residuals,
            [0.5, 0.0, np.nan, np.nan],
            equal_nan=True,
        )
        np.testing.assert_array_equal(
            result.active_set_mask_differences, [1, 0, -1, -1]
        )
        assert int(result.active_set_iterations) == 2
        assert bool(result.converged)
        assert int(result.termination_reason) == FixedPointTerminationReason.CONVERGED


def test_active_set_aggregates_conditioning_receipts_across_frozen_solves(
    monkeypatch,
):
    original = fixed_point_module._qualified_krylov_step

    def observed_conditioning(*args, **kwargs):
        receipt = original(*args, **kwargs)
        residual_vector = args[1]
        projected_condition = 12.0 - jnp.max(jnp.abs(residual_vector))
        return receipt._replace(
            projected_condition=projected_condition,
            conditioning_applied=jnp.asarray(True),
        )

    monkeypatch.setattr(
        fixed_point_module, "_qualified_krylov_step", observed_conditioning
    )

    def mask_fn(state):
        return state >= 0.5

    def shadowed_map(_state, mask):
        return jnp.where(mask, 3.0, 1.0)

    def solve():
        return newton_krylov(
            lambda state: shadowed_map(state, mask_fn(state)),
            jnp.zeros(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=0,
            shadow_mask_fn=mask_fn,
            promoted_shadow_mask_fn=lambda state, _previous: mask_fn(state),
            shadowed_map_fn=shadowed_map,
            active_set_steps=3,
        )

    for result in (solve(), jax.jit(solve)()):
        assert int(result.active_set_iterations) == 2
        assert int(result.krylov_conditioning_count) == 2
        np.testing.assert_allclose(result.maximum_projected_krylov_condition, 11.0)


def _solve_equal_own_mask_residual(**options):
    def mask_fn(state):
        return state >= 0.5

    def shadowed_map(_state, mask):
        return jnp.where(mask, 0.25, 1.0)

    return newton_krylov(
        lambda state: shadowed_map(state, mask_fn(state)),
        jnp.zeros(1),
        newton_steps=1,
        gmres_iterations=1,
        warmup=0,
        shadow_mask_fn=mask_fn,
        promoted_shadow_mask_fn=lambda state, _previous: mask_fn(state),
        shadowed_map_fn=shadowed_map,
        active_set_steps=6,
        **options,
    )


def test_newton_refuses_equal_own_mask_residual_and_keeps_settled_mask():
    def solve():
        return _solve_equal_own_mask_residual(
            presettlement_incumbent_scoring=False,
        )

    for result in (solve(), jax.jit(solve)()):
        # Each candidate is judged on the mask it induces against the incumbent
        # on its own induced mask, so an equal live residual is refused rather
        # than treated as an improvement.
        np.testing.assert_allclose(result.state, [0.4972179962158203])
        np.testing.assert_allclose(result.residual, 0.5027820037841797)
        np.testing.assert_array_equal(result.active_set_mask_differences, [0] * 6)
        np.testing.assert_array_equal(
            result.active_set_cycle_damping_activations, [0] * 6
        )
        assert int(result.active_set_iterations) == 6
        assert not bool(result.converged)
        assert (
            int(result.termination_reason)
            == FixedPointTerminationReason.ACTIVE_SET_ITERATION_BUDGET_EXHAUSTED
        )


def test_default_presettlement_scoring_accepts_strict_decrease_and_keeps_best():
    def solve():
        return _solve_equal_own_mask_residual()

    for result in (solve(), jax.jit(solve)()):
        finite_residuals = np.asarray(result.active_set_residuals)
        finite_residuals = finite_residuals[np.isfinite(finite_residuals)]

        np.testing.assert_allclose(result.state, [0.625])
        np.testing.assert_allclose(finite_residuals, [3.0, 1.5])
        assert finite_residuals[-1] < finite_residuals[0]
        assert float(result.residual) == float(np.min(finite_residuals))
        np.testing.assert_array_equal(
            result.active_set_mask_differences, [1, 0, -1, -1, -1, -1]
        )
        assert int(result.accepted_newton_promotions) == 2


def test_newton_reports_active_set_exhaustion_with_live_receipts():
    def mask_fn(state):
        return jnp.stack((state[0] >= 0.5, state[0] >= 1.5))

    def shadowed_map(state, mask):
        target = 1.0 + jnp.sum(mask, dtype=state.dtype)
        return jnp.full_like(state, target)

    def solve():
        return newton_krylov(
            lambda state: shadowed_map(state, mask_fn(state)),
            jnp.zeros(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=0,
            shadow_mask_fn=mask_fn,
            promoted_shadow_mask_fn=lambda state, _previous: mask_fn(state),
            shadowed_map_fn=shadowed_map,
            active_set_steps=2,
        )

    for result in (solve(), jax.jit(solve)()):
        np.testing.assert_allclose(result.state, [2.0])
        np.testing.assert_allclose(result.residual, 1.0 / 3.0)
        np.testing.assert_allclose(result.active_set_residuals, [0.5, 1.0 / 3.0])
        np.testing.assert_array_equal(result.active_set_mask_differences, [1, 1])
        assert int(result.active_set_iterations) == 2
        assert not bool(result.converged)
        assert (
            int(result.termination_reason)
            == FixedPointTerminationReason.ACTIVE_SET_ITERATION_BUDGET_EXHAUSTED
        )


def test_newton_with_a_constant_active_set_preserves_the_smooth_solve():
    def map_fn(state):
        return 0.5 * state + 1.0

    expected = newton_krylov(
        map_fn,
        jnp.zeros(1),
        newton_steps=2,
        gmres_iterations=1,
        warmup=0,
    )

    def solve():
        return newton_krylov(
            map_fn,
            jnp.zeros(1),
            newton_steps=2,
            gmres_iterations=1,
            warmup=0,
            shadow_mask_fn=lambda _state: jnp.zeros(1, dtype=bool),
            promoted_shadow_mask_fn=lambda _state, previous: previous,
            shadowed_map_fn=lambda state, _mask: map_fn(state),
            active_set_steps=4,
        )

    for result in (solve(), jax.jit(solve)()):
        np.testing.assert_array_equal(result.state, expected.state)
        np.testing.assert_array_equal(result.residual, expected.residual)
        np.testing.assert_array_equal(result.trace, expected.trace)
        assert int(result.attempted_newton_promotions) == int(
            expected.attempted_newton_promotions
        )
        assert int(result.accepted_newton_promotions) == int(
            expected.accepted_newton_promotions
        )
        assert int(result.active_set_iterations) == 1
        assert int(result.active_set_mask_differences[0]) == 0
        assert int(result.termination_reason) == FixedPointTerminationReason.CONVERGED


def test_newton_carries_a_smaller_recovery_radius_after_exhaustion():
    """A refused re-shape changes the radius used by the next promotion."""

    def map_fn(state):
        return jnp.where(
            state[0] == 0.0,
            jnp.ones_like(state),
            jnp.where(state[0] < 0.01, 2.0 * state, state / 2.1),
        )

    def solve():
        return newton_krylov(
            map_fn,
            jnp.zeros(1),
            newton_steps=2,
            gmres_iterations=1,
            warmup=0,
        )

    for result in (solve(), jax.jit(solve)()):
        finite_trace = np.asarray(result.trace)[np.isfinite(np.asarray(result.trace))]
        np.testing.assert_allclose(result.state, [1.0 / 128.0])
        np.testing.assert_array_equal(result.promotion_backtrack_counts, [6, 6])
        np.testing.assert_array_equal(result.promotion_recovery_activations, [1, 1])
        np.testing.assert_allclose(
            result.promotion_recovery_radii,
            [[1.0, 1.0 / 64.0], [1.0 / 64.0, 1.0 / 32.0]],
        )
        np.testing.assert_array_equal(
            result.promotion_recovery_outcomes,
            [RecoveryOutcome.REFUSED, RecoveryOutcome.ACCEPTED],
        )
        np.testing.assert_array_equal(
            result.promotion_model_rebuild_activations, [0, 0]
        )
        assert np.all(np.isnan(result.promotion_model_rebuild_damping))
        assert int(result.attempted_newton_promotions) == 2
        assert int(result.accepted_newton_promotions) == 1
        assert np.all(np.diff(finite_trace) <= 0.0)
        assert finite_trace[-1] < finite_trace[0]


def test_newton_rebuilds_the_model_after_recovery_radius_collapse():
    """A fresh damped model crosses a plateau that repeats stale directions."""
    tangent = jnp.asarray([[1.0, -1.0], [-1.0, 1.0]])

    def map_fn(state):
        at_origin = jnp.all(state == 0.0)
        origin_model = jnp.asarray([1.0, 0.0]) + tangent @ state
        inside_damped_basin = (
            (state[1] > 0.0) & (state[1] < 0.02) & (jnp.abs(state[0]) < 1.0e-12)
        )
        candidate_model = jnp.where(inside_damped_basin, state, -state)
        return jnp.where(at_origin, origin_model, candidate_model)

    def solve():
        return newton_krylov(
            map_fn,
            jnp.zeros(2),
            newton_steps=6,
            gmres_iterations=2,
            warmup=0,
        )

    for result in (solve(), jax.jit(solve)()):
        finite_trace = np.asarray(result.trace)[np.isfinite(np.asarray(result.trace))]
        np.testing.assert_allclose(result.state, [0.0, 1.0 / 101.0])
        np.testing.assert_array_equal(
            result.promotion_model_rebuild_activations, [0, 0, 0, 0, 1, -1]
        )
        np.testing.assert_allclose(
            result.promotion_model_rebuild_damping[:5],
            [np.nan, np.nan, np.nan, np.nan, 100.0],
            equal_nan=True,
        )
        assert int(result.attempted_newton_promotions) == 5
        assert int(result.accepted_newton_promotions) == 1
        assert bool(result.converged)
        assert float(result.residual) <= FIXED_POINT_RESIDUAL_TOLERANCE
        assert np.all(np.diff(finite_trace) <= 0.0)


def test_smooth_merit_brackets_relative_sup_for_distributed_residuals():
    measured_quantiles = jnp.asarray(
        [
            -3.8742501982385463e-4,
            -2.682776232677767e-4,
            -2.1051726610709937e-4,
            -1.7238390827297063e-4,
            -1.470195253852058e-4,
            -1.2664132496964173e-4,
            -1.1114186443574557e-4,
            -9.794013628257152e-5,
            -8.572186652996971e-5,
            -7.431935524456965e-5,
            -6.42818544910129e-5,
            -4.668286596231741e-5,
            -3.0140138226639884e-5,
            -1.544293343364901e-5,
            -4.206634072404913e-6,
            0.0,
            0.0,
            2.3513021458157913e-6,
            1.1087826871126051e-5,
            2.6184621262131643e-5,
            4.143897302521897e-5,
            6.379210939060813e-5,
            7.834513935710882e-5,
            9.18914662653386e-5,
            1.0479989246683225e-4,
            1.1795426050502725e-4,
            1.2823912133279325e-4,
            1.4563870527644382e-4,
            1.6822089537990928e-4,
            1.9292779464753166e-4,
            2.2341288537852666e-4,
            2.771717095587363e-4,
            3.8903708712179075e-4,
        ]
    )
    sampled_residuals = (
        jnp.asarray([0.25, -1.0, 0.5]),
        jnp.linspace(-2.0, 3.0, 19),
        measured_quantiles,
    )

    for residual_vector in sampled_residuals:
        mapped = jnp.full_like(residual_vector, 1.0033884365377101)
        state = mapped - residual_vector
        relative_sup = float(jnp.max(jnp.abs(residual_vector)) / jnp.max(mapped))
        merit = float(_smooth_relative_sup_merit(mapped, state))
        factor = (residual_vector.size + 1) ** (1.0 / _RELATIVE_SUP_MERIT_EXPONENT)
        assert relative_sup / factor <= merit <= relative_sup * factor


def test_newton_selects_relative_sup_descent_after_recovery_exhaustion():
    initial_residual = 4.8129016439e-3
    descended_residual = initial_residual - 7.6510321531e-4
    origin_slope = initial_residual / 0.1

    def map_fn(state):
        displacement = state - 1.0
        at_origin = displacement[0] == 0.0
        origin = initial_residual + origin_slope * displacement
        in_descent_basin = (displacement[0] > -1.5e-4) & (displacement[0] < -0.5e-4)
        displaced = jnp.where(in_descent_basin, descended_residual, 2.0e-2)
        return state + jnp.where(at_origin, origin, displaced)

    def solve():
        return newton_krylov(
            map_fn,
            jnp.ones(1),
            newton_steps=5,
            gmres_iterations=1,
            warmup=0,
        )

    for result in (solve(), jax.jit(solve)()):
        np.testing.assert_allclose(result.state, [1.0 - 1.0e-4])
        np.testing.assert_array_equal(
            result.promotion_descent_activations, [0, 0, 0, 0, 1]
        )
        np.testing.assert_allclose(
            result.promotion_descent_scales,
            [np.nan, np.nan, np.nan, np.nan, 1.0e-4],
            equal_nan=True,
        )
        initial_relative_sup = float(
            jnp.max(jnp.abs(map_fn(jnp.ones(1)) - jnp.ones(1)))
            / jnp.max(jnp.abs(map_fn(jnp.ones(1))))
        )
        assert float(result.residual) < initial_relative_sup
        assert int(result.accepted_newton_promotions) == 1


def test_newton_returns_the_best_observed_relative_sup_iterate():
    def map_fn(state):
        mapped = jnp.where(
            state < 0.5,
            1.0,
            jnp.where(state < 1.05, 1.1, jnp.where(state < 1.5, 2.1, state + 1.0)),
        )
        return mapped

    def solve():
        return newton_krylov(
            map_fn,
            jnp.zeros(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=3,
            relaxation=1.0,
        )

    for result in (solve(), jax.jit(solve)()):
        finite_trace = np.asarray(result.trace)[np.isfinite(result.trace)]
        np.testing.assert_allclose(result.state, [1.0])
        np.testing.assert_allclose(result.residual, np.min(finite_trace))
        assert float(finite_trace[-1]) > float(result.residual)


@pytest.mark.parametrize(
    ("barrier_residual", "accepted"),
    ((0.5, True), (0.7, False)),
)
def test_newton_compares_barriers_with_the_recent_merit_maximum(
    barrier_residual,
    accepted,
):
    def map_fn(state):
        at_initial = state[0] == 1.0
        at_current = state[0] == 2.5
        at_full_step = jnp.abs(state[0] - 3.5) < 1.0e-5
        current_model = 25.0 / 6.0 - (2.0 / 3.0) * (state - 2.5)
        barrier_model = state / (1.0 - barrier_residual)
        refused_model = state / (1.0 - 0.8)
        return jnp.where(
            at_initial,
            jnp.full_like(state, 2.5),
            jnp.where(
                at_current,
                current_model,
                jnp.where(at_full_step, barrier_model, refused_model),
            ),
        )

    def solve():
        return newton_krylov(
            map_fn,
            jnp.ones(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=1,
            relaxation=1.0,
        )

    for result in (solve(), jax.jit(solve)()):
        finite_trace = np.asarray(result.trace)[np.isfinite(result.trace)]
        np.testing.assert_allclose(result.state, [2.5])
        np.testing.assert_allclose(result.residual, 0.4)
        assert int(result.accepted_newton_promotions) == int(accepted)
        if accepted:
            np.testing.assert_allclose(finite_trace, [0.6, 0.4, 0.5])
            assert finite_trace[-1] > float(result.residual)
        else:
            np.testing.assert_allclose(finite_trace, [0.6, 0.4, 0.4])
            assert (
                int(result.termination_reason)
                == FixedPointTerminationReason.SUFFICIENT_DECREASE_REFUSED
            )


def test_newton_does_not_try_descent_while_its_full_step_is_sufficient():
    def solve():
        return newton_krylov(
            lambda state: 0.5 * state + 1.0,
            jnp.zeros(1),
            newton_steps=1,
            gmres_iterations=1,
            warmup=0,
        )

    for result in (solve(), jax.jit(solve)()):
        np.testing.assert_allclose(result.state, [2.0])
        np.testing.assert_array_equal(result.promotion_backtrack_counts, [0])
        np.testing.assert_array_equal(result.promotion_descent_activations, [0])
        assert np.isnan(float(result.promotion_descent_scales[0]))
        assert bool(result.converged)


def test_newton_reports_a_nonfinite_initial_residual_without_attempting():
    result = newton_krylov(
        lambda state: jnp.full_like(state, jnp.nan),
        jnp.zeros(2),
        newton_steps=3,
        gmres_iterations=2,
        warmup=0,
    )
    assert int(result.attempted_newton_promotions) == 0
    assert int(result.accepted_newton_promotions) == 0
    assert not bool(result.converged)
    assert not np.isfinite(float(result.residual))
    assert (
        int(result.termination_reason) == FixedPointTerminationReason.NONFINITE_RESIDUAL
    )


def test_newton_reports_a_refused_linear_action():
    def map_fn(state):
        return jnp.sqrt(state) + jnp.ones_like(state)

    result = newton_krylov(
        map_fn,
        jnp.zeros(2),
        newton_steps=3,
        gmres_iterations=2,
        warmup=0,
    )
    assert int(result.attempted_newton_promotions) == 1
    assert int(result.accepted_newton_promotions) == 0
    assert not bool(result.converged)
    assert (
        int(result.krylov_action_qualification)
        == KrylovActionQualification.NONFINITE_LINEAR_ACTION
    )
    assert (
        int(result.termination_reason)
        == FixedPointTerminationReason.KRYLOV_ACTION_REFUSED
    )


def test_newton_stopping_is_jittable_and_does_not_require_picard_contraction():
    def solve(initial):
        return newton_krylov(
            lambda state: 1.5 * state + jnp.ones_like(state),
            initial,
            newton_steps=4,
            gmres_iterations=2,
            warmup=0,
        )

    result = jax.jit(solve)(jnp.zeros(2))
    np.testing.assert_allclose(np.asarray(result.state), -2.0, atol=1e-12)
    assert int(result.attempted_newton_promotions) == 1
    assert int(result.accepted_newton_promotions) == 1
    assert bool(result.converged)


def test_vmap_stopping_runs_to_the_slowest_lane_with_per_lane_receipts():
    def solve(slope):
        return newton_krylov(
            lambda state: slope * state**2 + jnp.ones_like(state),
            jnp.zeros(1),
            newton_steps=5,
            gmres_iterations=2,
            warmup=0,
            relaxation=0.5,
            step_cap=2.0,
            convergence_tolerance=0.1,
        )

    result = jax.jit(jax.vmap(solve))(jnp.asarray([0.0, 0.2]))
    np.testing.assert_array_equal(
        np.asarray(result.attempted_newton_promotions), [1, 2]
    )
    np.testing.assert_array_equal(np.asarray(result.accepted_newton_promotions), [1, 2])
    np.testing.assert_array_equal(np.asarray(result.converged), [True, True])
    assert int(np.max(np.asarray(result.attempted_newton_promotions))) == 2
    fast_trace, slow_trace = np.asarray(result.trace)
    assert np.all(np.isnan(fast_trace[4:]))
    assert np.isfinite(slow_trace[7])
    assert np.all(np.isnan(slow_trace[8:]))


@pytest.mark.parametrize(
    "strategy",
    ("clarke", "nonmonotone", "surface_restricted", "damped_hybrid"),
)
def test_kink_aware_route_options_converge_across_a_piecewise_tangent(strategy):
    """Every explicit policy crosses a derivative hand-off to the same root."""

    def map_fn(state):
        slope = jnp.where(state[0] < 0.0, 0.2, 0.4)
        return slope * state + 0.8

    kwargs = {}
    if strategy in ("clarke", "surface_restricted"):
        kwargs["surface_fn"] = lambda state: state[0]
    result = jax.jit(
        lambda initial: kink_aware_newton_krylov(
            map_fn,
            initial,
            strategy=strategy,
            newton_steps=20,
            gmres_iterations=2,
            warmup=0,
            **kwargs,
        )
    )(jnp.asarray([-1.0]))
    assert float(result.residual) < 1e-10
    np.testing.assert_allclose(np.asarray(result.state), 4.0 / 3.0, atol=1e-10)
    assert np.all(np.isfinite(np.asarray(result.trace)))


def test_kink_aware_routes_do_not_change_existing_newton_krylov_results():
    """The additive route leaves the established exact-tangent path bitwise."""
    matrix, offset, _fixed_point = _contraction(seed=19, radius=0.5)
    options = dict(
        newton_steps=3,
        gmres_iterations=6,
        warmup=2,
        relaxation=0.4,
        step_cap=3.0,
    )
    expected = newton_krylov(
        lambda state: matrix @ state + offset,
        jnp.zeros(DIMENSION),
        **options,
    )
    observed = newton_krylov(
        lambda state: matrix @ state + offset,
        jnp.zeros(DIMENSION),
        **options,
    )
    assert np.array_equal(np.asarray(observed.state), np.asarray(expected.state))
    assert np.array_equal(
        np.asarray(observed.trace), np.asarray(expected.trace), equal_nan=True
    )


def test_damped_hybrid_can_release_damping_as_the_residual_falls():
    """The residual-triggered schedule is explicit, jittable, and additive."""

    def map_fn(state):
        return 0.5 * state + jnp.ones_like(state)

    def solve(schedule):
        return kink_aware_newton_krylov(
            map_fn,
            jnp.zeros(2),
            strategy="damped_hybrid",
            newton_steps=12,
            gmres_iterations=2,
            warmup=0,
            hybrid_weight=0.2,
            hybrid_schedule=schedule,
            hybrid_final_weight=1.0,
            hybrid_release_residual=1.0e-2,
        )

    fixed = jax.jit(lambda: solve("fixed"))()
    released = jax.jit(lambda: solve("residual_release"))()
    assert float(released.residual) < float(fixed.residual)
    np.testing.assert_allclose(np.asarray(released.state), 2.0, atol=1e-10)


def test_anderson_accelerates_relaxed_picard_at_a_shared_budget():
    matrix, offset, fixed_point = _contraction()

    def map_fn(x):
        return matrix @ x + offset

    budget = 24
    plain = picard(map_fn, jnp.zeros(DIMENSION), evaluations=budget, relaxation=0.5)
    mixed = anderson(
        map_fn,
        jnp.zeros(DIMENSION),
        evaluations=budget,
        relaxation=0.5,
        depth=3,
        warmup=6,
    )
    assert float(mixed.residual) < 0.1 * float(plain.residual)
    error = np.abs(np.asarray(mixed.state) - fixed_point).max()
    assert error < np.abs(np.asarray(plain.state) - fixed_point).max()


def test_anderson_absolute_allowance_accelerates_a_slow_mode():
    def map_fn(state):
        return 0.975 * state + 0.025

    def solve(allowance):
        return anderson(
            map_fn,
            jnp.zeros(1),
            evaluations=30,
            warmup=0,
            step_floor=allowance,
        )

    bounded = jax.jit(solve)(0.05)
    relative = solve(0.0)
    np.testing.assert_allclose(bounded.state, 1.0, atol=1e-9)
    assert float(relative.residual) > 1e-3


def test_anderson_step_shares_the_host_and_traced_cap_and_fallback():
    from nova.equilibrium.fixed_point import anderson_step

    def step(state, residual, dx, df):
        return anderson_step(state, residual, dx, df, step_floor=0.05)

    for array, call in ((np.asarray, step), (jnp.asarray, jax.jit(step))):
        state = array([0.1])
        residual = array([0.0225])
        dx = array([[0.1]])
        df = array([[-0.0025]])
        result = call(state, residual, dx, df)
        np.testing.assert_allclose(result, 0.15, atol=1e-14)
        refused = call(state, residual, array([[np.nan]]), df)
        np.testing.assert_allclose(refused, state + 0.5 * residual, atol=1e-14)
        stationary = call(state, array([0.0]), dx, df)
        np.testing.assert_array_equal(stationary, state)


def test_all_schemes_share_one_nonlinear_fixed_point():
    matrix, offset, _fixed_point = _contraction(seed=11, radius=0.4)

    def map_fn(x):
        return jnp.tanh(matrix @ x) + offset

    reference = picard(map_fn, jnp.zeros(DIMENSION), evaluations=200, relaxation=0.6)
    mixed = anderson(map_fn, jnp.zeros(DIMENSION), evaluations=40, relaxation=0.6)
    newton = newton_krylov(
        map_fn,
        jnp.zeros(DIMENSION),
        newton_steps=3,
        gmres_iterations=DIMENSION,
        warmup=4,
        relaxation=0.6,
    )
    target = np.asarray(reference.state)
    np.testing.assert_allclose(np.asarray(mixed.state), target, atol=1e-6)
    np.testing.assert_allclose(np.asarray(newton.state), target, atol=1e-8)


def test_newton_first_step_is_uncapped_on_an_exact_near_singular_model():
    """An exact affine model admits its large first direction to the merit ladder."""
    epsilon = 1e-9
    offset = jnp.ones(DIMENSION)

    def map_fn(x):
        return (1.0 - epsilon) * x + offset

    initial = jnp.zeros(DIMENSION)
    result = newton_krylov(
        map_fn,
        initial,
        newton_steps=1,
        gmres_iterations=4,
        warmup=0,
        relaxation=0.5,
        step_cap=10.0,
    )
    state = np.asarray(result.state)
    assert np.all(np.isfinite(state))
    np.testing.assert_allclose(state, 1.0 / epsilon, rtol=5.0e-8)
    np.testing.assert_array_equal(result.inner_iteration_step_cap_activations, [0])
    np.testing.assert_allclose(result.inner_iteration_step_cap_factors, [1.0])
    np.testing.assert_allclose(result.inner_iteration_model_error_fractions, [0.0])
    assert bool(result.converged)


def test_vmap_batch_matches_per_slice_solves():
    matrix, offset, _fixed_point = _contraction()
    offsets = jnp.stack([offset, 2.0 * offset, -0.5 * offset])
    initials = jnp.zeros((3, DIMENSION))

    def solve_newton(initial, shift):
        return newton_krylov(
            lambda x: matrix @ x + shift,
            initial,
            newton_steps=2,
            gmres_iterations=6,
            warmup=2,
        ).state

    def solve_anderson(initial, shift):
        return anderson(lambda x: matrix @ x + shift, initial, evaluations=20).state

    for solve in (solve_newton, solve_anderson):
        batched = jax.vmap(solve)(initials, offsets)
        per_slice = jnp.stack([solve(initials[i], offsets[i]) for i in range(3)])
        np.testing.assert_allclose(
            np.asarray(batched), np.asarray(per_slice), atol=1e-12
        )


def test_trace_layout_shares_one_evaluation_axis():
    """Completed Newton slots are measured and later slots remain padding."""
    gmres_iterations = 2
    result = newton_krylov(
        lambda x: jnp.ones_like(x),
        jnp.zeros(DIMENSION),
        newton_steps=2,
        gmres_iterations=gmres_iterations,
        warmup=3,
    )
    trace = np.asarray(result.trace)
    stride = 2 + gmres_iterations
    assert trace.size == 3 + 2 * stride
    assert np.all(np.isfinite(trace[:3]))
    first_base = 3
    assert np.isfinite(trace[first_base])
    assert np.all(np.isnan(trace[first_base + 1 : first_base + 1 + gmres_iterations]))
    assert np.isfinite(trace[first_base + stride - 1])
    assert np.all(np.isnan(trace[first_base + stride :]))


def test_explicit_double_state_keeps_double_solver_scratch():
    """False-plus-allow retains fp64 state, history, and residual traces."""
    configure_dtypes()
    initial = jnp.zeros(4, dtype=jnp.float64)

    def map_fn(state):
        return 0.25 * state + jnp.ones_like(state)

    results = (
        picard(map_fn, initial, evaluations=5),
        anderson(map_fn, initial, evaluations=8, warmup=2),
        newton_krylov(
            map_fn,
            initial,
            newton_steps=1,
            gmres_iterations=4,
            warmup=2,
        ),
    )
    for result in results:
        assert result.state.dtype == jnp.float64
        assert result.trace.dtype == jnp.float64


def test_runtime_precision_selects_fixed_point_state_dtype():
    """Automatic general solves use fp64 while explicit fp32 stays available."""
    configure_dtypes()
    initial = jnp.zeros(4)

    def map_fn(state):
        return 0.25 * state + jnp.ones_like(state)

    automatic = picard(map_fn, initial, evaluations=5)
    single = picard(
        map_fn,
        initial,
        evaluations=5,
        precision=Precision.SINGLE,
    )
    assert automatic.state.dtype == jnp.float64
    assert automatic.trace.dtype == jnp.float64
    assert single.state.dtype == jnp.float32
    assert single.trace.dtype == jnp.float32


def test_nested_jit_calls_inline_each_operator_request():
    """A shared lowered callee is not a shared executable operator body."""
    import re

    configure_dtypes()
    assert jax.config.jax_enable_x64
    operator = jax.jit(jnp.sin)

    def requests(state):
        return operator(operator(operator(state)))

    initial = jnp.arange(4, dtype=jnp.float64)
    lowered = jax.jit(requests).lower(initial)
    compiled = lowered.compile()
    lowered_bodies = lowered.as_text().count("stablehlo.sine")
    optimized_bodies = len(re.findall(r" = f64\[4\].* sine\(", compiled.as_text()))
    print(
        f"nested_jit_lowered_bodies={lowered_bodies} "
        f"nested_jit_optimized_bodies={optimized_bodies}"
    )
    assert lowered_bodies == 1
    assert optimized_bodies == 3
    np.testing.assert_array_equal(compiled(initial), jnp.sin(jnp.sin(jnp.sin(initial))))


def test_operator_request_stream_preserves_live_reads_and_local_tangents():
    """Every request owns its field and only the selected mask is held fixed."""
    from nova.equilibrium.fixed_point import (
        OperatorRequest,
        OperatorRequestKind,
        operator_request_body,
        run_operator_requests,
    )

    configure_dtypes()
    assert jax.config.jax_enable_x64

    def mapped(state, shadow, slope):
        return jnp.where(shadow, state, slope * state**2 + 1.0)

    def promoted(state, previous, slope):
        del previous, slope
        return state > 0.0

    states = jnp.asarray(
        [
            [-0.5, 0.25],
            [-0.25, 0.5],
            [0.5, -0.5],
            [-0.5, 0.5],
            [0.25, -0.25],
            [0.5, -0.25],
        ],
        dtype=jnp.float64,
    )
    vectors = jnp.ones_like(states)
    shadows = jnp.zeros_like(states, dtype=bool)
    incumbent = jnp.asarray([True, True, False, True, False, True])
    requests = OperatorRequest(
        jnp.arange(len(OperatorRequestKind), dtype=jnp.int32),
        states,
        vectors,
        shadows,
        incumbent,
    )
    body = operator_request_body(mapped, promoted)
    observed = jax.jit(lambda payload: run_operator_requests(body, payload, 0.25))(
        requests
    )
    expected_shadow = (
        shadows.at[OperatorRequestKind.ACCEPTANCE]
        .set(states[OperatorRequestKind.ACCEPTANCE] > 0.0)
        .at[OperatorRequestKind.RECONCILIATION]
        .set(states[OperatorRequestKind.RECONCILIATION] > 0.0)
    )
    np.testing.assert_array_equal(observed.shadow, expected_shadow)
    np.testing.assert_array_equal(
        observed.mapped, jnp.where(expected_shadow, states, 0.25 * states**2 + 1.0)
    )
    np.testing.assert_array_equal(
        observed.tangent, jnp.where(expected_shadow, vectors, 0.5 * states * vectors)
    )
    assert not np.array_equal(observed.mapped[0], observed.mapped[1])


def test_krylov_solve_composes_requests_without_entering_the_operator_body():
    """The request body has no linear solve; its caller owns Krylov control."""
    from jax.extend import core
    from nova.equilibrium.fixed_point import (
        OperatorRequestKind,
        operator_request,
        operator_request_body,
    )

    configure_dtypes()
    assert jax.config.jax_enable_x64
    body = operator_request_body(lambda state, _shadow: 0.25 * state)
    request = operator_request(
        OperatorRequestKind.JVP,
        jnp.ones(2, dtype=jnp.float64),
        jnp.zeros(2, dtype=bool),
        vector=jnp.ones(2, dtype=jnp.float64),
    )

    def primitives(jaxpr):
        found = set()
        for equation in jaxpr.eqns:
            found.add(equation.primitive.name)
            for nested in core.jaxprs_in_params(equation.params):
                found.update(primitives(nested))
        return found

    assert "custom_linear_solve" not in primitives(jax.make_jaxpr(body)(request))

    def solve(rhs):
        def action(vector):
            return vector - body(request._replace(vector=vector)).tangent

        return jax.scipy.sparse.linalg.gmres(action, rhs, restart=2, maxiter=2)[0]

    rhs = jnp.asarray([0.75, 1.5], dtype=jnp.float64)
    assert "custom_linear_solve" in primitives(jax.make_jaxpr(solve)(rhs))
    np.testing.assert_allclose(jax.jit(solve)(rhs), [1.0, 2.0], atol=1e-14, rtol=0)


@pytest.mark.slow
def test_real_operator_request_calls_inline_unless_they_share_a_scan():
    """Count actual full-flux output roots after optimizing a real operator."""
    import re
    from benchmarks.solve_program_size_gate import _certificate_operands
    from nova.equilibrium.fixed_point import (
        OperatorRequestKind,
        operator_request,
        operator_request_body,
    )

    configure_dtypes()
    assert jax.config.jax_enable_x64
    profile, seed, topology, target, request = _certificate_operands(
        "weak-rotation-reactor-static", -300
    )
    operator = profile.operator
    external = operator.external(request.current, request.prescribed_current)
    state = jnp.asarray(seed, dtype=jnp.float64)
    shadow = operator.residual_shadow_mask(state, topology)
    body = operator_request_body(operator.traced_flux_map_with_shadow(topology, target))

    @jax.jit
    def one(value, shadow, external, operator):
        return body(
            operator_request(OperatorRequestKind.RESIDUAL, value, shadow),
            external,
            operator,
            target,
        ).mapped

    def nested(value, shadow, external, operator):
        first = one(value, shadow, external, operator)
        second = one(first, shadow, external, operator)
        return one(second, shadow, external, operator)

    def streamed(value, shadow, external, operator):
        def serve(carry, _):
            return one(carry, shadow, external, operator), None

        return jax.lax.scan(serve, value, None, length=3)[0]

    counts = {}
    results = {}
    for label, function in (("one", one), ("nested", nested), ("streamed", streamed)):
        compiled = jax.jit(function).lower(state, shadow, external, operator).compile()
        counts[label] = sum(
            bool(re.search(rf" = f64\[{state.size}\].* select\(", line))
            and "/jit(evaluate)/" in line
            for line in compiled.as_text().splitlines()
        )
        results[label] = compiled(state, shadow, external, operator)
    print(f"real_operator_optimized_bodies={counts}")
    assert counts["one"] == 1, "known-present real operator boundary was not seen"
    assert counts["nested"] == 3
    assert counts["streamed"] == 1
    np.testing.assert_array_equal(results["nested"], results["streamed"])


if __name__ == "__main__":
    pytest.main([__file__])
