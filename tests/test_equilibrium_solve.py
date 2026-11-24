"""Newton-GMRES convergence, accepted-step receipts and tracing identity."""

# ruff: noqa: E402
from nova.jax.config import configure_dtypes

configure_dtypes()

from collections import Counter
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nova.equilibrium import solve

assert jax.config.jax_enable_x64 is True

TOLERANCE = 1e-12
CORRECTIONS_TO_TOLERANCE = 4
NEIGHBOUR_OFFSET = 1e-5


def _map(state, operands):
    """Analytic nonlinear map with a known root at ``state == operands[0]``."""
    root, coupling = operands
    error = state - root
    return error + coupling @ (error**2)


ROOT = jnp.asarray([1.0, 1.0])
COUPLING = jnp.asarray([[0.5, 0.1], [0.1, 0.5]])
OPERANDS = (ROOT, COUPLING)
START = ROOT + jnp.asarray([0.2, 0.3])


def _hlo_constants(lowered):
    """Shapes of every literal-producing HLO operation in a lowered program."""
    source = lowered.compiler_ir("hlo").as_hlo_text(print_large_constants=False)
    expression = re.compile(
        r"^\s*([^\s=]+)\s*=\s*([a-z0-9]+)\[([0-9,]*)\].*\bconstant\("
    )
    shapes = []
    for line in source.splitlines():
        found = expression.match(line)
        if found is not None:
            shape = tuple(int(v) for v in found.group(3).split(",") if v)
            # Empty constraint telemetry contains no literal data.
            if 0 not in shape:
                shapes.append(shape)
    return shapes


def _constant_multiset(lowered):
    """Count literal types, shapes and values independently of instruction names."""
    source = lowered.compiler_ir("hlo").as_hlo_text(print_large_constants=True)
    constants = Counter(
        re.findall(
            r"^\s*[^=\n]+ = ([a-z0-9]+\[[0-9,]*\](?:\{[^}]*\})?) constant\((.*)\)$",
            source,
            re.M,
        )
    )
    assert constants, "the HLO instrument must see the known algorithm literals"
    return constants


def _lower_request(state, operands, *, baked_scalar=False):
    """Lower one request, optionally inserting a host-captured norm defect."""
    residual = _map
    if baked_scalar:
        captured = 1e-3 * float(np.linalg.norm(np.asarray(state)))

        def residual(value, ops):
            return _map(value, ops) + captured

    factored = solve.factor(_map, state, operands)
    return jax.jit(
        lambda value, ops, fac: solve.fixed_point(
            residual, value, ops, factor=fac, max_corrections=2
        )
    ).lower(state, operands, factored)


def _assert_request_constants_invariant(lower_request=_lower_request):
    requests = (
        (START, OPERANDS),
        (START * 8, OPERANDS),
        (START, (ROOT, COUPLING * 0.7)),
    )
    constants = [_constant_multiset(lower_request(*request)) for request in requests]
    for observed in constants[1:]:
        assert observed == constants[0], "request values changed the HLO constants"


@pytest.mark.slow
def test_cold_converges_to_tolerance_in_four_corrections():
    result = solve.fixed_point(_map, START, OPERANDS)
    assert bool(result.converged)
    assert int(result.corrections) == CORRECTIONS_TO_TOLERANCE
    assert float(result.residual) <= TOLERANCE


@pytest.mark.slow
def test_cold_residual_reduction_is_quadratic():
    residuals = [
        float(solve.fixed_point(_map, START, OPERANDS, max_corrections=step).residual)
        for step in range(1, CORRECTIONS_TO_TOLERANCE + 1)
    ]
    for previous, following in zip(residuals, residuals[1:]):
        assert following < previous
        assert following <= previous**2 * 10
    assert residuals[-1] <= TOLERANCE


@pytest.mark.slow
def test_neighbouring_factor_preconditions_two_corrections():
    predecessor = ROOT + NEIGHBOUR_OFFSET
    factored = solve.factor(_map, predecessor, OPERANDS)
    start = ROOT + jnp.asarray([NEIGHBOUR_OFFSET, -NEIGHBOUR_OFFSET])

    single = solve.fixed_point(
        _map, start, OPERANDS, factor=factored, max_corrections=1
    )
    assert not bool(single.converged)

    result = solve.fixed_point(
        _map, start, OPERANDS, factor=factored, max_corrections=2
    )
    assert int(result.corrections) == 2
    assert bool(result.converged)
    assert float(result.residual) <= TOLERANCE


@pytest.mark.slow
def test_inexact_preconditioner_still_solves_the_current_jacobian():
    predecessor = ROOT + NEIGHBOUR_OFFSET
    factored = solve.factor(_map, predecessor, OPERANDS)
    perturbed = solve.Factor(lu=factored.lu * 1.02, pivots=factored.pivots)
    start = ROOT + jnp.asarray([NEIGHBOUR_OFFSET, -NEIGHBOUR_OFFSET])

    result = solve.fixed_point(
        _map, start, OPERANDS, factor=perturbed, max_corrections=2
    )
    assert float(result.residual) <= TOLERANCE
    assert bool(result.converged)


@pytest.mark.slow
def test_vmap_over_sixteen_states_all_converge():
    count = 16
    roots = jnp.stack(
        [jnp.asarray([1.0 + 0.1 * index, 0.5 - 0.05 * index]) for index in range(count)]
    )
    starts = roots + jnp.asarray([0.15, -0.12])
    couplings = jnp.broadcast_to(COUPLING, (count, 2, 2))

    solved = jax.jit(jax.vmap(lambda state, ops: solve.fixed_point(_map, state, ops)))(
        starts, (roots, couplings)
    )
    assert int(jnp.sum(solved.converged)) == count
    assert float(jnp.max(solved.residual)) <= TOLERANCE


@pytest.mark.slow
def test_compiled_solve_carries_no_state_scaled_constant():
    def constants_for(dimension):
        root = jnp.arange(dimension, dtype=jnp.float64) + 1.0
        coupling = jnp.eye(dimension, dtype=jnp.float64) * 0.5
        operands = (root, coupling)
        factored = solve.factor(_map, root, operands)
        program = jax.jit(
            lambda state, ops, fac: solve.fixed_point(
                _map, state, ops, factor=fac, max_corrections=2
            )
        )
        lowered = program.lower(root, operands, factored)
        return _hlo_constants(lowered)

    small = constants_for(2)
    large = constants_for(6)
    assert small and large
    for shape in small + large:
        assert shape == ()

    captured = jnp.asarray([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    trapped = jax.jit(lambda state: state + captured).lower(jnp.zeros_like(captured))
    assert (captured.size,) in _hlo_constants(trapped)
    with pytest.raises(AssertionError):
        for shape in _hlo_constants(trapped):
            assert shape == ()


@pytest.mark.slow
def test_compiled_constants_are_invariant_to_request_values():
    _assert_request_constants_invariant()


@pytest.mark.slow
def test_constant_invariance_rejects_a_state_derived_scalar():
    def baked(state, operands):
        return _lower_request(state, operands, baked_scalar=True)

    with pytest.raises(AssertionError, match="request values changed"):
        _assert_request_constants_invariant(baked)


def test_forward_policy_carries_the_solver_policy_through_serialization():
    import json

    from nova.equilibrium.solve_request import ForwardSolvePolicy

    policy = ForwardSolvePolicy(solve={"max_corrections": 3, "krylov_dimension": 2})
    restored = ForwardSolvePolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored.solve == solve.SolvePolicy(max_corrections=3, krylov_dimension=2)
    result = solve.fixed_point(_map, START, OPERANDS, policy=restored.solve)
    assert int(result.corrections) == 3
    assert not bool(result.converged)
    with pytest.raises(TypeError, match="SolvePolicy"):
        ForwardSolvePolicy(solve="unresolved")
    with pytest.raises(ValueError, match="krylov_dimension"):
        ForwardSolvePolicy(solve={"krylov_dimension": 0})


def _constrained(state, operands):
    root, coupling = operands
    raw = _map(state, operands)
    scales = jnp.asarray([3.0], state.dtype)
    equations = raw.at[-1].divide(scales[0])
    return equations, solve.ResidualInfo(
        jnp.max(jnp.abs(raw[:-1])),
        raw[-1:],
        scales,
        jnp.asarray(True),
        jnp.int32(1),
    )


@pytest.mark.slow
def test_history_last_record_agrees_with_terminal_receipt():
    result = solve.fixed_point(_constrained, START, OPERANDS, has_aux=True)
    assert bool(result.converged)
    count = int(result.corrections)
    assert count > 1
    selected = np.flatnonzero(np.asarray(result.history.valid))
    np.testing.assert_array_equal(selected, np.arange(count))
    for index in selected:
        _, observed = _constrained(result.history.state[index], OPERANDS)
        np.testing.assert_allclose(
            result.history.residual[index],
            observed.global_residual,
            atol=1e-16,
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            result.history.row_residuals[index],
            observed.row_residuals,
            atol=1e-16,
            rtol=1e-14,
        )
        np.testing.assert_array_equal(
            result.history.row_scales[index], observed.row_scales
        )
    last = selected[-1]
    np.testing.assert_array_equal(result.history.state[last], result.state)
    np.testing.assert_array_equal(result.history.residual[last], result.residual)
    np.testing.assert_array_equal(
        result.history.row_residuals[last], result.info.row_residuals
    )
    np.testing.assert_array_equal(
        result.history.scaled_rows[last],
        result.info.row_residuals / result.info.row_scales,
    )
    np.testing.assert_array_equal(result.initial_state, START)


@pytest.mark.slow
def test_traced_terminal_states_are_bit_identical_to_eager():
    roots = jnp.stack((ROOT, ROOT + 0.7, ROOT - 0.4))
    starts = roots + jnp.asarray([0.2, 0.3])
    eager = [
        solve.fixed_point(_map, state, (root, COUPLING))
        for state, root in zip(starts, roots)
    ]
    compiled = jax.jit(lambda state, ops: solve.fixed_point(_map, state, ops))
    batched = jax.jit(
        jax.vmap(lambda state, root: solve.fixed_point(_map, state, (root, COUPLING)))
    )(starts, roots)
    for index, result in enumerate(eager):
        traced = compiled(starts[index], (roots[index], COUPLING))
        assert bool(result.converged) and bool(batched.converged[index])
        for actual in (traced.state, batched.state[index]):
            np.testing.assert_array_equal(
                np.asarray(actual).view(np.uint64),
                np.asarray(result.state).view(np.uint64),
            )


@pytest.mark.slow
def test_qualifying_seed_has_empty_history():
    result = solve.fixed_point(_map, ROOT, OPERANDS)
    assert bool(result.converged)
    assert int(result.reason) == solve.Termination.ALREADY_CONVERGED
    assert int(result.corrections) == 0
    assert not np.any(result.history.valid)
    np.testing.assert_array_equal(result.state, ROOT)


@pytest.mark.slow
def test_zero_budget_evaluates_seed_without_accepting_a_step():
    result = solve.fixed_point(_map, START, OPERANDS, max_corrections=0)
    assert not bool(result.converged)
    assert result.history.valid.shape == (0,)
    assert int(result.evaluations) == 1
    assert int(result.reason) == solve.Termination.ITERATION_LIMIT


@pytest.mark.slow
def test_invalid_trials_exhaust_search_without_entering_history():
    def restricted(state, operands):
        raw, info = _constrained(state, operands)
        return raw, info._replace(valid=jnp.all(state >= START))

    result = solve.fixed_point(restricted, START, OPERANDS, has_aux=True)
    assert not bool(result.converged)
    assert int(result.reason) == solve.Termination.LINE_SEARCH_EXHAUSTED
    assert int(result.rejected_trials) == solve.BACKTRACKING_STEPS
    assert int(result.corrections) == 0
    assert not np.any(result.history.valid)
    np.testing.assert_array_equal(result.state, START)


@pytest.mark.slow
def test_singular_direction_is_refused():
    def constant(state, operands):
        return jnp.ones_like(state) * operands

    result = solve.fixed_point(constant, START, jnp.asarray(1.0))
    assert not bool(result.converged)
    assert int(result.reason) == solve.Termination.LINEAR_FAILURE
    assert int(result.corrections) == 0


@pytest.mark.slow
def test_constraint_residual_prevents_false_convergence():
    def row_only(state, operands):
        value, info = _constrained(state, operands)
        return value, info._replace(global_residual=jnp.asarray(0.0))

    result = solve.fixed_point(row_only, START, OPERANDS, has_aux=True)
    assert int(result.corrections) > 0
    assert bool(result.converged)
    assert (
        np.max(np.abs(result.info.row_residuals / result.info.row_scales)) <= TOLERANCE
    )


@pytest.mark.slow
def test_map_body_occurs_once_in_optimized_scan():
    def marked(state, operands):
        with jax.named_scope("residual_body"):
            return jnp.sin(_map(state, operands))

    def count(function, *args):
        executable = jax.jit(function).lower(*args).compile()
        source = executable.as_text()
        return sum(
            bool(re.search(r'op_name="[^"]*/(?:jvp\()?residual_body\)?/sin"', line))
            and " fusion(" not in line
            for line in source.splitlines()
        )

    control = count(marked, START, OPERANDS) - count(_map, START, OPERANDS)
    assert control == 1
    duplicate = count(
        lambda state, ops: (marked(state, ops), marked(state + 0.1, ops)),
        START,
        OPERANDS,
    )
    assert duplicate == 2
    unmarked = count(
        lambda state, ops: solve.fixed_point(_map, state, ops), START, OPERANDS
    )
    marked_count = count(
        lambda state, ops: solve.fixed_point(marked, state, ops), START, OPERANDS
    )
    assert marked_count - unmarked == 1
