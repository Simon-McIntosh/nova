"""Newton-GMRES over a pure residual with one primal/tangent request site.

A fixed-capacity scan serves initial, Krylov, direction-check and line-search
requests through the same JVP. Geometry and factors are runtime operands.
History contains accepted states only; its validity mask separates observations
from fixed-shape padding. Batched calls retain scalar arithmetic order.
"""

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg

__all__ = [
    "Factor",
    "SolveResult",
    "SolvePolicy",
    "SolveHistory",
    "ResidualInfo",
    "Termination",
    "factor",
    "fixed_point",
]

BACKTRACKING_STEPS = 12
DEFAULT_MAX_CORRECTIONS = 25
DEFAULT_TOLERANCE = 1e-12


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Factor:
    """A dense LU factorisation of the map's Jacobian at one state."""

    lu: jax.Array
    pivots: jax.Array


def _inf_norm(vector):
    """Infinity norm of a flat residual, the solver's convergence measure."""
    return jnp.max(jnp.abs(vector))


def factor(residual_fn, state, operands):
    """Lu-factor the dense Jacobian of ``residual_fn`` at ``state``.

    ``residual_fn`` is pure and takes ``(state, operands)``; ``state`` is flat.
    Every Jacobian column is one vmapped ``jax.jvp`` over identity directions,
    so a single traced program builds the whole matrix.
    """
    flat = jnp.asarray(state).reshape(-1)
    directions = jnp.eye(flat.size, dtype=flat.dtype)

    def column(direction):
        _, tangent = jax.jvp(
            lambda probe: residual_fn(probe, operands), (flat,), (direction,)
        )
        return tangent

    columns = jax.vmap(column)(directions)
    lu, pivots = jsp_linalg.lu_factor(columns.T)
    return Factor(lu=lu, pivots=pivots)


class _DampedResult(NamedTuple):
    state: object
    auxiliary: object
    residual: jax.Array
    scale: jax.Array
    evaluations: jax.Array


def _damped_scale(
    evaluate,
    state,
    step,
    current,
    auxiliary,
    *,
    active=True,
    max_steps=BACKTRACKING_STEPS,
    tolerance=0.0,
    keep_incumbent=True,
):
    """Search dyadic updates with one validity flag and mask per lane.

    ``evaluate(state)`` returns the norm, validity and auxiliary read together.
    State and auxiliary pytrees share the leading shape of ``current``; scalar
    norms also work under vmap. Each pending lane stops at its first valid
    reduction (or tolerance), retaining the incumbent if no trial improves it.
    With ``keep_incumbent=False`` the smallest-residual valid trial is retained
    instead, allowing escape from a non-smooth residual's local plateau.
    ``evaluations`` counts whole-batch calls, including companion lanes.
    """
    dtype = current.dtype
    active = jnp.broadcast_to(jnp.asarray(active, bool), current.shape)

    def choose(mask, trial, retained):
        return jax.tree.map(
            lambda value, prior: jnp.where(
                mask.reshape(mask.shape + (1,) * (value.ndim - mask.ndim)),
                value,
                prior,
            ),
            trial,
            retained,
        )

    def condition(carry):
        return jnp.any(carry[6]) & (carry[5] < max_steps)

    def body(carry):
        best, best_aux, best_norm, best_scale, scale, calls, pending, tried = carry
        proposed = jax.tree.map(
            lambda value, change: (
                value
                + scale.reshape(scale.shape + (1,) * (value.ndim - scale.ndim)) * change
            ),
            state,
            step,
        )
        trial = choose(pending, proposed, best)
        norm, valid, trial_aux = evaluate(trial)
        valid = valid & jnp.isfinite(norm)
        better = (
            pending
            & valid
            & ((norm < best_norm) | (~tried & ~jnp.asarray(keep_incumbent)))
        )
        return (
            choose(better, trial, best),
            choose(better, trial_aux, best_aux),
            jnp.where(better, norm, best_norm),
            jnp.where(better, scale, best_scale),
            scale * jnp.asarray(0.5, dtype),
            calls + 1,
            pending & (~valid | ((norm >= current) & (norm > tolerance))),
            tried | (pending & valid),
        )

    initial = (
        state,
        auxiliary,
        jnp.where(jnp.isfinite(current), current, jnp.inf),
        jnp.zeros_like(current),
        jnp.ones_like(current),
        jnp.int32(0),
        active,
        jnp.zeros_like(active),
    )
    best, best_aux, best_norm, scale, _, calls, _, _ = jax.lax.while_loop(
        condition,
        body,
        initial,
    )
    return _DampedResult(best, best_aux, best_norm, scale, calls)


@dataclass(frozen=True)
class SolvePolicy:
    """Finite Newton, Krylov and Armijo budgets for a pure residual."""

    tolerance: float = DEFAULT_TOLERANCE
    max_corrections: int = DEFAULT_MAX_CORRECTIONS
    krylov_dimension: int = 30
    max_restarts: int = 4
    max_backtracks: int = BACKTRACKING_STEPS
    linear_tolerance: float = 1e-8
    armijo: float = 1e-4

    def __post_init__(self):
        if self.max_corrections < 0:
            raise ValueError("max_corrections cannot be negative")
        for name in ("krylov_dimension", "max_restarts", "max_backtracks"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("tolerance", "linear_tolerance", "armijo"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must lie between zero and one")


class Termination(IntEnum):
    """Terminal reasons carried as integers through traced programs."""

    ITERATION_LIMIT = 0
    CONVERGED = 1
    ALREADY_CONVERGED = 2
    INVALID_INITIAL = 3
    LINEAR_FAILURE = 4
    NON_DESCENT = 5
    LINE_SEARCH_EXHAUSTED = 6


class ResidualInfo(NamedTuple):
    """Measurements from the residual's own map evaluation.

    ``global_residual`` is the relative sup over the whole flux carrier.
    Rows retain their physical residuals and declared positive scales. A
    failed topology or booking sets ``valid`` false; it never masks equations.
    The generic array-only residual uses its infinity norm and empty rows.
    """

    global_residual: jax.Array
    row_residuals: jax.Array
    row_scales: jax.Array
    valid: jax.Array
    boundary_class: jax.Array


class SolveHistory(NamedTuple):
    """Accepted-step slots, with no seed or rejected trial counted as a step."""

    state: jax.Array
    residual: jax.Array
    row_residuals: jax.Array
    row_scales: jax.Array
    scaled_rows: jax.Array
    boundary_class: jax.Array
    step_scale: jax.Array
    valid: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SolveResult:
    """Terminal state and the measurements recorded when it was accepted."""

    state: jax.Array
    residual: jax.Array
    converged: jax.Array
    corrections: jax.Array
    factor: Factor | None
    initial_state: jax.Array
    info: ResidualInfo
    history: SolveHistory
    reason: jax.Array
    evaluations: jax.Array
    rejected_trials: jax.Array


class _Phase(IntEnum):
    INITIAL = 0
    ARNOLDI = 1
    CHECK_DIRECTION = 2
    SEARCH = 3
    DONE = 4


class _Stream(NamedTuple):
    state: jax.Array
    value: jax.Array
    info: ResidualInfo
    phase: jax.Array
    reason: jax.Array
    corrections: jax.Array
    evaluations: jax.Array
    rejected_trials: jax.Array
    basis: jax.Array
    triangular: jax.Array
    cosine: jax.Array
    sine: jax.Array
    rhs: jax.Array
    column: jax.Array
    restarts: jax.Array
    step: jax.Array
    slope: jax.Array
    scale: jax.Array
    backtracks: jax.Array
    history: SolveHistory


def _dot(left, right):
    return jnp.dot(left, right, precision=jax.lax.Precision.HIGHEST)


def _norm(vector):
    return jnp.sqrt(_dot(vector, vector))


def _valid(value, info):
    return (
        info.valid
        & jnp.all(jnp.isfinite(value))
        & jnp.isfinite(info.global_residual)
        & (info.global_residual >= 0)
        & jnp.all(jnp.isfinite(info.row_residuals))
        & jnp.all(jnp.isfinite(info.row_scales) & (info.row_scales > 0))
    )


def _converged(value, info, tolerance):
    return (
        _valid(value, info)
        & (info.global_residual <= tolerance)
        & jnp.all(jnp.abs(info.row_residuals / info.row_scales) <= tolerance)
    )


@lru_cache(maxsize=32)
def _program(residual_fn, policy, has_aux):
    """Cache a scalar program by evaluator and static budgets, never by arrays."""

    def evaluate(state, operands):
        if has_aux:
            return residual_fn(state, operands)
        value = residual_fn(state, operands)
        empty = jnp.zeros((0,), dtype=value.dtype)
        return value, ResidualInfo(
            jnp.zeros((), value.dtype), empty, empty, jnp.asarray(True), jnp.int32(-1)
        )

    @jax.jit
    @jax.custom_batching.sequential_vmap
    def run(state, operands, supplied):
        dimension = min(policy.krylov_dimension, state.size)
        dtype = state.dtype
        shape = jax.eval_shape(evaluate, state, operands)[1]
        info = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shape)
        history = SolveHistory(
            jnp.full((policy.max_corrections, state.size), jnp.nan, dtype),
            jnp.full((policy.max_corrections,), jnp.nan, dtype),
            jnp.full(
                (policy.max_corrections, *info.row_residuals.shape), jnp.nan, dtype
            ),
            jnp.full((policy.max_corrections, *info.row_scales.shape), jnp.nan, dtype),
            jnp.full(
                (policy.max_corrections, *info.row_residuals.shape), jnp.nan, dtype
            ),
            jnp.full((policy.max_corrections,), -1, jnp.int32),
            jnp.zeros((policy.max_corrections,), dtype),
            jnp.zeros((policy.max_corrections,), bool),
        )
        initial = _Stream(
            state,
            jnp.zeros_like(state),
            info,
            jnp.int32(_Phase.INITIAL),
            jnp.int32(Termination.ITERATION_LIMIT),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.zeros((dimension + 1, state.size), dtype),
            jnp.eye(dimension, dtype=dtype),
            jnp.zeros(dimension, dtype),
            jnp.zeros(dimension, dtype),
            jnp.zeros(dimension + 1, dtype),
            jnp.int32(0),
            jnp.int32(0),
            jnp.zeros_like(state),
            jnp.asarray(0.0, dtype),
            jnp.asarray(1.0, dtype),
            jnp.int32(0),
            history,
        )

        def precondition(vector):
            if supplied is None:
                return vector
            return jsp_linalg.lu_solve((supplied.lu, supplied.pivots), vector)

        def start_cycle(stream, rhs):
            magnitude = _norm(rhs)
            return stream._replace(
                phase=jnp.int32(_Phase.ARNOLDI),
                basis=jnp.concatenate(
                    (
                        (rhs / jnp.where(magnitude > 0, magnitude, 1.0))[None],
                        jnp.zeros_like(stream.basis[1:]),
                    )
                ),
                triangular=jnp.eye(dimension, dtype=dtype),
                cosine=jnp.zeros_like(stream.cosine),
                sine=jnp.zeros_like(stream.sine),
                rhs=jnp.concatenate((magnitude[None], jnp.zeros_like(stream.rhs[1:]))),
                column=jnp.int32(0),
            )

        def initial_response(stream, value, tangent, observed):
            del tangent
            if not has_aux:
                observed = observed._replace(global_residual=_inf_norm(value))
            converged = _converged(value, observed, policy.tolerance)
            valid = _valid(value, observed)
            stream = start_cycle(stream._replace(value=value, info=observed), -value)
            return stream._replace(
                phase=jnp.where(
                    converged | ~valid | (policy.max_corrections == 0),
                    _Phase.DONE,
                    _Phase.ARNOLDI,
                ).astype(jnp.int32),
                reason=jnp.where(
                    ~valid,
                    Termination.INVALID_INITIAL,
                    jnp.where(
                        converged,
                        Termination.ALREADY_CONVERGED,
                        Termination.ITERATION_LIMIT,
                    ),
                ).astype(jnp.int32),
            )

        def arnoldi_response(stream, value, tangent, observed):
            del value, observed
            column = stream.column
            projection = _dot(stream.basis, tangent)
            remainder = tangent - _dot(projection, stream.basis)
            repeated = _dot(stream.basis, remainder)
            remainder = remainder - _dot(repeated, stream.basis)
            projection = projection + repeated
            magnitude = _norm(remainder)
            breakdown = magnitude <= jnp.finfo(dtype).eps * _norm(tangent)
            basis = stream.basis.at[column + 1].set(
                jnp.where(
                    breakdown, 0.0, remainder / jnp.where(magnitude > 0, magnitude, 1.0)
                )
            )
            projected = projection.at[column + 1].set(magnitude)

            def rotate(index, vector):
                upper, lower = vector[index], vector[index + 1]
                cosine, sine = stream.cosine[index], stream.sine[index]
                changed = vector.at[index].set(cosine * upper + sine * lower)
                changed = changed.at[index + 1].set(-sine * upper + cosine * lower)
                return jnp.where(index < column, changed, vector)

            projected = jax.lax.fori_loop(0, dimension, rotate, projected)
            radius = jnp.hypot(projected[column], projected[column + 1])
            safe_radius = jnp.where(radius > 0, radius, 1.0)
            cosine = projected[column] / safe_radius
            sine = projected[column + 1] / safe_radius
            projected = projected.at[column].set(radius).at[column + 1].set(0.0)
            triangular = stream.triangular.at[:, column].set(projected[:-1])
            rhs = stream.rhs.at[column].set(cosine * stream.rhs[column])
            rhs = rhs.at[column + 1].set(-sine * stream.rhs[column])
            done = (
                (column + 1 == dimension)
                | breakdown
                | (
                    jnp.abs(rhs[column + 1])
                    <= policy.linear_tolerance * _norm(stream.value)
                )
            )

            def finish(_):
                active_rhs = jnp.where(jnp.arange(dimension) <= column, rhs[:-1], 0.0)
                coefficients = jsp_linalg.solve_triangular(triangular, active_rhs)
                return stream.step + precondition(_dot(coefficients, basis[:-1]))

            step = jax.lax.cond(done, finish, lambda _: stream.step, None)
            return stream._replace(
                phase=jnp.where(done, _Phase.CHECK_DIRECTION, _Phase.ARNOLDI).astype(
                    jnp.int32
                ),
                basis=basis,
                triangular=triangular,
                rhs=rhs,
                cosine=stream.cosine.at[column].set(cosine),
                sine=stream.sine.at[column].set(sine),
                column=column + 1,
                step=step,
            )

        def checked_direction(stream, value, tangent, observed):
            del value, observed
            error = -stream.value - tangent
            accurate = _norm(error) <= policy.linear_tolerance * _norm(stream.value)
            finite = jnp.all(jnp.isfinite(stream.step)) & jnp.all(jnp.isfinite(tangent))
            slope = _dot(stream.value, tangent)
            descent = slope < 0
            again = ~accurate & finite & (stream.restarts + 1 < policy.max_restarts)
            restarted = start_cycle(stream, error)
            return restarted._replace(
                phase=jnp.where(
                    again,
                    _Phase.ARNOLDI,
                    jnp.where(accurate & finite & descent, _Phase.SEARCH, _Phase.DONE),
                ).astype(jnp.int32),
                reason=jnp.where(
                    ~accurate | ~finite,
                    Termination.LINEAR_FAILURE,
                    jnp.where(~descent, Termination.NON_DESCENT, stream.reason),
                ).astype(jnp.int32),
                restarts=stream.restarts + 1,
                slope=slope,
                scale=jnp.asarray(1.0, dtype),
                backtracks=jnp.int32(0),
            )

        def search_response(stream, value, tangent, observed):
            del tangent
            if not has_aux:
                observed = observed._replace(global_residual=_inf_norm(value))
            accepted = _valid(value, observed) & (
                0.5 * _dot(value, value)
                <= 0.5 * _dot(stream.value, stream.value)
                + policy.armijo * stream.scale * stream.slope
            )

            def accept(_):
                state = stream.state + stream.scale * stream.step
                index = stream.corrections
                entry = SolveHistory(
                    state,
                    observed.global_residual,
                    observed.row_residuals,
                    observed.row_scales,
                    observed.row_residuals / observed.row_scales,
                    observed.boundary_class,
                    stream.scale,
                    jnp.asarray(True),
                )
                written = jax.tree.map(
                    lambda array, leaf: array.at[index].set(leaf), stream.history, entry
                )
                converged = _converged(value, observed, policy.tolerance)
                stream_next = start_cycle(
                    stream._replace(
                        state=state,
                        value=value,
                        info=observed,
                        corrections=index + 1,
                        step=jnp.zeros_like(state),
                        restarts=jnp.int32(0),
                        history=written,
                    ),
                    -value,
                )
                return stream_next._replace(
                    phase=jnp.where(
                        converged | (index + 1 == policy.max_corrections),
                        _Phase.DONE,
                        _Phase.ARNOLDI,
                    ).astype(jnp.int32),
                    reason=jnp.where(
                        converged, Termination.CONVERGED, Termination.ITERATION_LIMIT
                    ).astype(jnp.int32),
                )

            def reject(_):
                exhausted = stream.backtracks + 1 == policy.max_backtracks
                return stream._replace(
                    phase=jnp.where(exhausted, _Phase.DONE, _Phase.SEARCH).astype(
                        jnp.int32
                    ),
                    reason=jnp.where(
                        exhausted, Termination.LINE_SEARCH_EXHAUSTED, stream.reason
                    ).astype(jnp.int32),
                    scale=stream.scale * 0.5,
                    backtracks=stream.backtracks + 1,
                    rejected_trials=stream.rejected_trials + 1,
                )

            return jax.lax.cond(accepted, accept, reject, None)

        def serve(stream):
            trial = jnp.where(
                stream.phase == _Phase.SEARCH,
                stream.state + stream.scale * stream.step,
                stream.state,
            )
            direction = jnp.where(
                stream.phase == _Phase.ARNOLDI,
                precondition(stream.basis[stream.column]),
                jnp.where(
                    stream.phase == _Phase.CHECK_DIRECTION,
                    stream.step,
                    jnp.zeros_like(state),
                ),
            )
            value, linear_action, observed = jax.linearize(
                lambda point: evaluate(point, operands),
                trial,
                has_aux=True,
            )
            tangent = linear_action(direction)
            consumers = (
                initial_response,
                arnoldi_response,
                checked_direction,
                search_response,
            )
            # A zero correction budget still evaluates the seed, but has no
            # history slot into which a traced acceptance branch could write.
            if policy.max_corrections == 0:
                updated = initial_response(stream, value, tangent, observed)
            else:
                updated = jax.lax.switch(
                    stream.phase, consumers, stream, value, tangent, observed
                )
            return updated._replace(evaluations=stream.evaluations + 1)

        def microstep(stream, _):
            return jax.lax.cond(
                stream.phase != _Phase.DONE, serve, lambda value: value, stream
            ), None

        slots = 1 + policy.max_corrections * (
            policy.max_restarts * (dimension + 1) + policy.max_backtracks
        )
        terminal, _ = jax.lax.scan(microstep, initial, None, length=slots)
        return SolveResult(
            terminal.state,
            terminal.info.global_residual,
            _converged(terminal.value, terminal.info, policy.tolerance),
            terminal.corrections,
            supplied,
            state,
            terminal.info,
            terminal.history,
            terminal.reason,
            terminal.evaluations,
            terminal.rejected_trials,
        )

    return run


def fixed_point(
    residual_fn,
    state,
    operands,
    *,
    factor=None,
    tolerance=DEFAULT_TOLERANCE,
    max_corrections=DEFAULT_MAX_CORRECTIONS,
    policy=None,
    has_aux=False,
):
    """Solve a pure residual with Newton-GMRES and one Armijo line search.

    ``residual_fn(state, operands)`` returns the scaled flat equations, or
    ``(equations, ResidualInfo)`` when ``has_aux=True``. The latter records
    the physical map norm, row scales and topology validity from that same
    evaluation. An optional LU factor preconditions GMRES; the current JVP
    always determines the correction. Padding is excluded by ``history.valid``.
    """
    if policy is None:
        policy = SolvePolicy(tolerance=tolerance, max_corrections=max_corrections)
    elif tolerance != DEFAULT_TOLERANCE or max_corrections != DEFAULT_MAX_CORRECTIONS:
        raise ValueError("pass either policy or individual solve options")
    flat = jnp.asarray(state).reshape(-1)
    if flat.size == 0:
        raise ValueError("a solve requires at least one unknown")
    return _program(residual_fn, policy, has_aux)(flat, operands, factor)
