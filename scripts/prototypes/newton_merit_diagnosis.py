"""Measure one saved state's Newton direction and its local merit landscape.

NOVA_DIAGNOSIS_STATE names the saved state; NOVA_DIAGNOSIS_OUTPUT names the
shared output directory. The diagnostic stops the inner iteration before any
line-search trial and records baseline discrepancies without terminating.
"""

# ruff: noqa: E402

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import os
import subprocess
from time import perf_counter

from nova.jax.config import configure_dtypes

configure_dtypes()
import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from benchmarks import solovev_certificate as certificate
from nova.equilibrium import clip_quadrature, forward_operator, gs, solve, topology
from nova.equilibrium.solve_request import ForwardSolvePolicy
from scripts.analytic_oracle_fixtures import measure as fixture
from scripts.prototypes.support import certificate_fixtures


OUTPUT = Path(os.environ["NOVA_DIAGNOSIS_OUTPUT"])
SAVED = Path(os.environ["NOVA_DIAGNOSIS_STATE"])
PRIOR = SAVED.with_name("receipt.json")
STARTED = perf_counter()
RESULTS = {}
JOURNAL = None
RELATIVE_STEPS = (1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11)


def record(event, **values):
    row = {"event": event, "wall_seconds": perf_counter() - STARTED, **values}
    RESULTS[event] = row
    JOURNAL.write(json.dumps(row, allow_nan=False) + "\n")
    JOURNAL.flush()
    os.fsync(JOURNAL.fileno())
    with (OUTPUT / "diagnosis.json").open("w") as stream:
        json.dump(RESULTS, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print("DIAGNOSIS " + json.dumps(row), flush=True)


def record_residual_reproduction(recomputed_residual, saved_residual, device):
    """Persist a changed baseline as evidence before any further diagnosis."""
    recomputed_residual = float(recomputed_residual)
    saved_residual = float(saved_residual)
    absolute_difference = abs(recomputed_residual - saved_residual)
    record(
        "residual-reproduction",
        recomputed_residual=recomputed_residual,
        saved_residual=saved_residual,
        absolute_difference=absolute_difference,
        relative_difference=absolute_difference / abs(saved_residual),
        device=device,
    )


def save_arrays(path, **arrays):
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, **{key: np.asarray(value) for key, value in arrays.items()}
        )
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def stop_before_search(capture):
    """Use the production inner iteration, then halt before any state update."""
    original = jax.lax.scan
    seen = []

    def direction_scan(body, initial, xs=None, *args, **kwargs):
        if not isinstance(initial, solve._Stream):
            return original(body, initial, xs, *args, **kwargs)
        seen.append(True)

        def direction_body(carry, item):
            stream, inner = carry
            following, output = body(stream, item)
            inner = inner + (stream.phase == solve._Phase.ARNOLDI).astype(jnp.int32)
            ready = (following.phase == solve._Phase.SEARCH) | (
                (following.phase == solve._Phase.DONE)
                & (stream.phase != solve._Phase.DONE)
            )

            def notify(_):
                jax.debug.callback(
                    capture,
                    following.step,
                    following.value,
                    following.info.global_residual,
                    following.rhs[0],
                    solve._norm(following.value),
                    following.slope,
                    inner,
                    following.restarts,
                    following.evaluations,
                    following.phase,
                    following.reason,
                    0.5 * solve._dot(following.value, following.value),
                    ordered=True,
                )
                return jnp.int32(0)

            jax.lax.cond(ready, notify, lambda _: jnp.int32(0), operand=None)
            following = following._replace(
                phase=jnp.where(ready, solve._Phase.DONE, following.phase).astype(
                    jnp.int32
                )
            )
            return (following, inner), output

        (terminal, _), output = original(
            direction_body, (initial, jnp.int32(0)), xs, *args, **kwargs
        )
        return terminal, output

    jax.lax.scan = direction_scan
    try:
        yield seen
    finally:
        jax.lax.scan = original


def extract_direction(residual, state, operands, policy, *, has_aux, label):
    captured = []
    state_host = np.asarray(state).copy()

    def capture(
        direction,
        equations,
        global_residual,
        linear_error,
        equation_norm,
        slope,
        iterations,
        cycles,
        evaluations,
        phase,
        reason,
        merit,
    ):
        item = {
            "direction": np.asarray(direction),
            "equations": np.asarray(equations),
            "global_residual": float(global_residual),
            "linear_residual_l2": float(linear_error),
            "equation_residual_l2": float(equation_norm),
            "linear_relative_residual": float(linear_error) / float(equation_norm),
            "merit_directional_derivative": float(slope),
            "merit": float(merit),
            "gmres_inner_iterations": int(iterations),
            "gmres_cycles": int(cycles),
            "evaluations": int(evaluations),
            "direction_phase": solve._Phase(int(phase)).name,
            "solver_reason": solve.Termination(int(reason)).name,
        }
        captured.append(item)
        save_arrays(
            OUTPUT / (label + "-direction.npz"),
            state=state_host,
            direction=item["direction"],
            equations=item["equations"],
        )
        record(
            label + "-direction",
            **{
                key: value
                for key, value in item.items()
                if key not in ("direction", "equations")
            },
        )

    started = perf_counter()
    with stop_before_search(capture) as seen:
        program = solve._program(residual, policy, has_aux)
        compiled = program.lower(state, operands, None).compile()
    assert len(seen) == 1, seen
    record(
        label + "-compiled",
        compile_seconds=perf_counter() - started,
        mode="initial residual, GMRES and direction check only; no line-search trials",
    )
    started = perf_counter()
    result = jax.block_until_ready(compiled(state, operands, None))
    jax.effects_barrier()
    assert len(captured) == 1, len(captured)
    assert int(result.corrections) == 0
    np.testing.assert_array_equal(np.asarray(result.state), np.asarray(state))
    record(
        label + "-state-preserved",
        accepted_corrections=0,
        state_bit_identical=True,
        execute_seconds=perf_counter() - started,
    )
    return captured[0]


def finite_difference(equation, state, operands, direction, tangent, relative):
    state_norm = float(jnp.linalg.norm(state))
    direction_norm = float(jnp.linalg.norm(direction))
    tangent_norm = float(jnp.linalg.norm(tangent))
    assert state_norm > 0 and direction_norm > 0 and tangent_norm > 0
    h = relative * state_norm / direction_norm
    plus_state = state + h * direction
    minus_state = state - h * direction
    plus = jax.block_until_ready(equation(plus_state, operands)[0])
    minus = jax.block_until_ready(equation(minus_state, operands)[0])
    derivative = (plus - minus) / (2 * h)
    error = float(jnp.linalg.norm(derivative - tangent)) / tangent_norm
    return {
        "relative_state_step": relative,
        "direction_multiplier": h,
        "state_norm_l2": state_norm,
        "direction_norm_l2": direction_norm,
        "jvp_norm_l2": tangent_norm,
        "finite_difference_norm_l2": float(jnp.linalg.norm(derivative)),
        "relative_jvp_error": error,
        "plus_minus_residual_difference_l2": float(jnp.linalg.norm(plus - minus)),
        "changed_plus_state_entries": int(jnp.count_nonzero(plus_state != state)),
        "changed_minus_state_entries": int(jnp.count_nonzero(minus_state != state)),
    }, derivative


def discrete_changes(base, trial):
    """Compare discrete leaves; retain full snapshots beside the compact report."""
    changes = {}
    for name in sorted(base.keys() | trial.keys()):
        left, right = base.get(name), trial.get(name)
        if left is None or right is None or left.shape != right.shape:
            changes[name] = {"layout_changed": True}
            continue
        if left.dtype.kind not in "biu":
            continue
        different = left != right
        if np.any(different):
            flat = np.flatnonzero(different)[:32]
            changes[name] = {
                "changed_entries": int(np.count_nonzero(different)),
                "first_flat_indices": flat.tolist(),
                "base_values": left.ravel()[flat].tolist(),
                "trial_values": right.ravel()[flat].tolist(),
            }
    return changes


def observed_equation(residual, state, operands):
    """Expose the actual read/clip decisions without altering the map result.

    Wrappers return every production value unchanged. Outer read decisions
    become auxiliary leaves. Local polynomial clips inside the current bank
    emit ordered callbacks, retaining their cell centres and discrete outputs.
    """
    snapshots = {}
    local_clips = []
    qualify = topology.Topology.read_qualification
    partition = forward_operator.ForwardFluxOperator._support_partition
    trace_clip = forward_operator._traced_clip
    quadratic_clip = clip_quadrature._quadratic_support

    def retain(prefix, tree):
        for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
            name = prefix + jax.tree_util.keystr(path)
            snapshots[name] = jnp.asarray(leaf)

    def observed_qualification(reader, *args, **kwargs):
        result = qualify(reader, *args, **kwargs)
        prefix = "qualification-" + str(len(snapshots))
        retain(prefix, result)
        return result

    def observed_partition(operator, psi, requested_class=None):
        result = partition(operator, psi, requested_class)
        masks, reading, _sample_flux, support = result
        retain("partition", masks)
        snapshots.update(
            {"read." + name: item for name, item in reading._asdict().items()}
        )
        snapshots["read.x_point_finite"] = jnp.isfinite(reading.x_point)
        for name in (
            "included",
            "boundary",
            "saddle",
            "vertex_count",
            "branch_vertex_count",
            "refused_cell_count",
            "area",
        ):
            snapshots["support." + name] = jnp.asarray(getattr(support, name))
        snapshots["support.covered"] = support.area > 0
        snapshots["support.profile_participation"] = masks.profile_participation
        reader = operator._fixed_design_topology
        census = reader.grid.candidate_census(operator.null_flux_pool(psi))
        retain("null-census", census)
        grid_flux, wall_flux = reader.split_flux_map(psi)
        del grid_flux
        snapshots["wall.bracket"] = reader.wall_anchor_bracket(
            wall_flux, operator.polarity
        )
        snapshots["wall.nearest_node"] = jnp.argmin(
            jnp.sum((reader.wall.coordinate - reading.wall_point) ** 2, axis=1)
        )
        return result

    def observed_clip(*args, **kwargs):
        support = trace_clip(*args, **kwargs)
        evaluator = kwargs["curve_evaluator"]
        vertices = jnp.asarray(args[0])[jnp.asarray(args[1])]
        active = jnp.arange(vertices.shape[1])[None, :] < jnp.asarray(args[2])[:, None]
        snapshots["clip.vertex_inside"] = active & (evaluator(vertices) > 0)
        snapshots["clip.participating"] = kwargs["participating_cell"]
        snapshots["clip.spline_fit_executed"] = evaluator.surface.fit_executed
        return support

    def capture_clip(centres, selected, included, boundary, saddle, count, branches):
        local_clips.append(
            {
                "centres": np.asarray(centres),
                "selected": np.asarray(selected),
                "included": np.asarray(included),
                "boundary": np.asarray(boundary),
                "saddle": np.asarray(saddle),
                "vertex_count": np.asarray(count),
                "branch_vertex_count": np.asarray(branches),
            }
        )

    def observed_quadratic(
        vertices, count, centres, coefficient, origin, scale, selected
    ):
        result = quadratic_clip(
            vertices, count, centres, coefficient, origin, scale, selected
        )
        jax.debug.callback(
            capture_clip,
            centres,
            selected,
            result.included,
            result.boundary,
            result.saddle,
            result.vertex_count,
            result.branch_vertex_count,
            ordered=True,
        )
        return result

    def evaluate(point, carried):
        snapshots.clear()
        result = residual(point, carried)
        return result, dict(snapshots)

    started = perf_counter()
    with (
        patch.object(topology.Topology, "read_qualification", observed_qualification),
        patch.object(
            forward_operator.ForwardFluxOperator,
            "_support_partition",
            observed_partition,
        ),
        patch.object(forward_operator, "_traced_clip", observed_clip),
        patch.object(clip_quadrature, "_quadratic_support", observed_quadratic),
    ):
        compiled = jax.jit(evaluate).lower(state, operands).compile()
    record(
        "discrete-observer-compiled",
        compile_seconds=perf_counter() - started,
        outer_leaves=len(snapshots),
        local_clip_callbacks=True,
    )

    def observe(label, point, plain):
        local_clips.clear()
        (value, _info), observed = jax.block_until_ready(compiled(point, operands))
        jax.effects_barrier()
        arrays = {name: np.asarray(leaf) for name, leaf in observed.items()}
        for index, local in enumerate(local_clips):
            arrays.update(
                {f"local-clip-{index}.{key}": item for key, item in local.items()}
            )
        difference = np.asarray(value) - np.asarray(plain)
        path = OUTPUT / (label + "-discrete.npz")
        save_arrays(path, **arrays)
        locations = {
            name: [
                float(item) if np.isfinite(item) else None
                for item in arrays["read." + name]
            ]
            for name in ("axis", "wall_point", "boundary", "x_point")
        }
        record(
            label + "-observer",
            snapshot=str(path),
            residual_bit_identical=bool(np.array_equal(value, plain)),
            residual_difference_l2=float(np.linalg.norm(difference)),
            residual_difference_relative=float(
                np.linalg.norm(difference) / np.linalg.norm(plain)
            ),
            local_clip_calls=len(local_clips),
            locations_rz=locations,
            included_cells=int(np.count_nonzero(arrays["support.included"])),
            boundary_cells=int(np.count_nonzero(arrays["support.boundary"])),
        )
        assert local_clips, "local clipping observer must see known-present clips"
        assert np.any(arrays["support.included"]), "physical plasma must be present"
        return arrays

    return observe


def control():
    state = jnp.array([1.25, 0.5], dtype=jnp.float64)
    root = jnp.array([1.0, 1.0], dtype=jnp.float64)
    matrix = jnp.array([[2.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)

    def residual(value, operands):
        root, matrix = operands
        return matrix @ (value - root)

    policy = solve.SolvePolicy(max_corrections=1)
    found = extract_direction(
        residual, state, (root, matrix), policy, has_aux=False, label="control"
    )
    np.testing.assert_allclose(
        found["direction"], np.asarray(root - state), rtol=1e-13, atol=1e-15
    )
    assert found["direction_phase"] == "SEARCH" and found["gmres_inner_iterations"] == 2
    assert found["merit_directional_derivative"] < 0
    tangent = matrix @ jnp.asarray(found["direction"])
    equation = jax.jit(lambda value, ops: (residual(value, ops), jnp.int32(0)))
    errors = []
    roundoff_bounds = []
    for relative in RELATIVE_STEPS:
        row, _ = finite_difference(
            equation,
            state,
            (root, matrix),
            jnp.asarray(found["direction"]),
            tangent,
            relative,
        )
        errors.append(row["relative_jvp_error"])
        roundoff_bounds.append(32 * np.finfo(np.float64).eps / relative)
        assert row["plus_minus_residual_difference_l2"] > 0
    assert np.all(np.asarray(errors) < roundoff_bounds), (errors, roundoff_bounds)
    record(
        "control-passed",
        direction_matches_known_linear_solution=True,
        gmres_inner_iterations=2,
        accepted_corrections=0,
        finite_difference_relative_errors=errors,
        finite_difference_roundoff_bounds=roundoff_bounds,
    )
    solve._program.cache_clear()
    jax.clear_caches()


def plot_merit(rows, baseline):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from nova.media.ink import DEFAULT_INK

    plt.style.use(
        "/home/ITER/mcintos/Code/dotfiles/matplotlib/stylelib/data-ink.mplstyle"
    )
    figure, axes = plt.subplots(figsize=(14, 7.2), dpi=100)
    figure.subplots_adjust(left=0.11, right=0.97, bottom=0.16, top=0.82)
    alpha = np.asarray([row["step_length"] for row in rows])
    merit = np.asarray([row["merit"] for row in rows])
    assert np.all(alpha > 0) and np.all(merit > 0)
    axes.loglog(
        alpha,
        merit,
        color=DEFAULT_INK.flux_color,
        linewidth=3.0,
        marker="o",
        markersize=5,
        zorder=3,
        label="Measured merit",
    )
    axes.axhline(
        baseline,
        color="#929292",
        linestyle="--",
        linewidth=2.4,
        zorder=1,
        label="Returned-state merit",
    )
    axes.set_xlabel("Step length")
    axes.set_ylabel(r"Merit $\frac{1}{2}\|F\|_2^2$")
    axes.set_xlim(1e-12, 1.0)
    axes.margins(y=0.12)
    # Label only ticks inside the plotted logarithmic intervals.
    axes.set_xticks(np.logspace(-12, 0, 7))
    lower, upper = np.log10(axes.get_ylim())
    axes.set_yticks(10.0 ** np.arange(np.ceil(lower), np.floor(upper) + 1))
    axes.xaxis.set_minor_formatter(NullFormatter())
    axes.yaxis.set_minor_formatter(NullFormatter())
    figure.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False)
    save_figure(figure, "merit-versus-step")


def save_figure(figure, name):
    """Check every label before saving a slide-sized SVG and raster preview."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Text

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    texts = []
    for artist in figure.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        assert (
            box.x0 >= 0 and box.y0 >= 0 and box.x1 <= canvas.x1 and box.y1 <= canvas.y1
        ), artist.get_text()
        texts.append((artist.get_text(), box))
    overlaps = []
    for index, (left_name, left_box) in enumerate(texts):
        for right_name, right_box in texts[index + 1 :]:
            if left_box.overlaps(right_box):
                overlaps.append([left_name, right_name])
    assert not overlaps, overlaps
    svg = OUTPUT / (name + ".svg")
    png = OUTPUT / (name + ".png")
    figure.savefig(svg, format="svg", metadata={"Date": None})
    figure.savefig(png, dpi=100)
    # The physical slide dimensions are shared by the SVG and its raster preview.
    source = svg.read_text().replace(
        'width="1008pt" height="518.4pt"', 'width="31.1111cm" height="16cm"'
    )
    assert 'width="31.1111cm" height="16cm"' in source
    svg.write_text(source)
    plt.close(figure)
    record(
        name + "-rendered",
        svg=str(svg),
        preview=str(png),
        text_bounds_checked=True,
        text_overlaps=overlaps,
        canvas_inches=[14, 7.2],
    )


def plot_discrimination(differences, rows, baseline, slope):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullFormatter
    from nova.media.ink import DEFAULT_INK

    plt.style.use(
        "/home/ITER/mcintos/Code/dotfiles/matplotlib/stylelib/data-ink.mplstyle"
    )
    color = DEFAULT_INK.flux_color

    def log_ticks(axis, lower, upper):
        axis.set_major_locator(FixedLocator(10.0 ** np.arange(lower, upper + 1)))
        axis.set_major_formatter(LogFormatterMathtext())
        axis.set_minor_formatter(NullFormatter())

    figure, axes = plt.subplots(figsize=(14, 7.2), dpi=100)
    figure.subplots_adjust(left=0.11, right=0.97, bottom=0.16, top=0.82)
    h = np.asarray([row["direction_multiplier"] for row in differences])
    error = np.asarray([row["relative_jvp_error"] for row in differences])
    axes.loglog(
        h,
        error,
        color=color,
        linewidth=3,
        marker="o",
        markersize=6,
        zorder=3,
        label="Measured error",
    )
    # A two-decade reference names the slope; it is not a fitted error law.
    anchor = np.argmin(error)
    reference_h = np.asarray([h[anchor], h[anchor] * 100])
    axes.loglog(
        reference_h,
        error[anchor] * (reference_h / h[anchor]) ** 2,
        color="#929292",
        linewidth=2.4,
        linestyle="--",
        label=r"$h^2$ reference",
    )
    axes.set_xlabel(r"Direction multiplier $h$ in $x \pm h d$")
    axes.set_ylabel(r"Relative JVP error $\|D_hF - Jd\|_2 / \|Jd\|_2$")
    lower = int(np.floor(np.log10(h.min())))
    upper = int(np.ceil(np.log10(max(h.max(), reference_h.max()))))
    axes.set_xlim(10.0**lower, 10.0**upper)
    log_ticks(axes.xaxis, lower, upper)
    low, high = np.log10(axes.get_ylim())
    log_ticks(axes.yaxis, int(np.ceil(low)), int(np.floor(high)))
    figure.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False)
    save_figure(figure, "finite-difference-error")

    figure, panels = plt.subplots(1, 2, figsize=(14, 7.2), dpi=100)
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.17, top=0.82, wspace=0.35)
    alpha = np.asarray([row["step_length"] for row in rows])
    merit = np.asarray([row["merit"] for row in rows])
    secant = np.asarray([row["secant_slope"] for row in rows])
    panels[0].semilogx(
        alpha,
        (merit - baseline) / baseline,
        color=color,
        linewidth=3,
        marker="o",
        markersize=5,
        zorder=3,
        label="Measured",
    )
    panels[0].semilogx(
        alpha,
        alpha * slope / baseline,
        color="#929292",
        linewidth=2.4,
        linestyle="--",
        zorder=1,
        label="Local JVP model",
    )
    panels[1].semilogx(
        alpha,
        (secant - slope) / abs(slope),
        color=color,
        linewidth=3,
        marker="o",
        markersize=5,
        zorder=3,
    )
    panels[1].axhline(0.0, color="#929292", linewidth=2.4, linestyle="--", zorder=1)
    panels[0].set_yscale("symlog", linthresh=1e-5)
    panels[1].set_yscale("symlog", linthresh=1e-2)
    quantities = (
        np.concatenate(((merit - baseline) / baseline, alpha * slope / baseline)),
        np.concatenate(((secant - slope) / abs(slope), [0.0])),
    )
    for axes, values, threshold in zip(panels, quantities, (1e-5, 1e-2), strict=True):
        lower, upper = float(values.min()), float(values.max())
        axes.set_ylim(
            lower - max(abs(lower) * 0.1, threshold * 0.25),
            upper + max(abs(upper) * 0.1, threshold * 0.25),
        )
    panels[0].set_ylabel("Relative merit change")
    panels[1].set_ylabel("(Merit secant − JVP slope) / |JVP slope|")
    for axes in panels:
        axes.set_xlabel("Step length")
        axes.set_xlim(1e-8, 1e-3)
        log_ticks(axes.xaxis, -8, -3)
        axes.yaxis.set_minor_formatter(NullFormatter())
        # Only visible symlog ticks enter the mechanical label check.
        low, high = axes.get_ylim()
        ticks = [tick for tick in axes.get_yticks() if low <= tick <= high]
        axes.yaxis.set_major_locator(FixedLocator(ticks))
    figure.legend(
        *panels[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
    )
    save_figure(figure, "merit-and-secant")


def main():
    global JOURNAL
    OUTPUT.mkdir(parents=True, exist_ok=True)
    JOURNAL = (OUTPUT / "results.jsonl").open("x", buffering=1)
    assert jax.config.jax_enable_x64
    assert jax.default_backend() == "gpu"
    with np.load(SAVED, allow_pickle=False) as data:
        saved_state = np.asarray(data["state"]).copy()
        saved_initial = np.asarray(data["initial"]).copy()
        saved_residual = float(data["residual"])
    prior = json.loads(PRIOR.read_text())
    record(
        "saved-state-read",
        state_path=str(SAVED),
        state_sha256=hashlib.sha256(saved_state.tobytes()).hexdigest(),
        state_unknowns=saved_state.size,
        saved_residual=saved_residual,
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        module=solve.__file__,
        cwd=str(Path.cwd().resolve()),
        device=str(jax.devices()),
        device_kind=jax.devices()[0].device_kind,
        jax_version=jax.__version__,
        jaxlib_version=jaxlib.__version__,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    control()
    name = "weak-rotation-reactor-static"
    carrier, source, exact = certificate._case(name, clip_mode="exact")
    record("building-carrier")
    machine = certificate_fixtures.cached_carrier(carrier, -2000, None)
    assert machine.cache["semantic_key"] == prior["carrier_cache"]["semantic_key"]
    coordinates = np.vstack(
        (machine.node, machine.wall_node, machine.sample_coordinates)
    )
    analytic = jnp.asarray(
        certificate._exact_state(name, exact, coordinates), dtype=jnp.float64
    )
    np.testing.assert_array_equal(np.asarray(analytic), saved_initial)
    operator = fixture.forward_operator(source, machine).with_clip_mode("exact")
    physical, exterior, exterior_receipt = fixture.cached_fixture_exterior(
        source,
        exact,
        machine,
        operator,
        np.asarray(analytic),
        support_arm="exact",
        store=certificate_fixtures.exterior_store(),
    )
    assert exterior_receipt["semantic_key"] == prior["exterior_cache"]["semantic_key"]
    target, _, _ = certificate._closed_form_current_target(
        name, source, operator, physical
    )
    span = jnp.asarray(
        abs(float(fixture._analytic_axis_flux(exact))), dtype=jnp.float64
    )
    external = jnp.asarray(exterior, dtype=jnp.float64)
    record(
        "fixture-reproduced",
        realised_cells=len(machine.node),
        carrier_cache=machine.cache,
        exterior_cache=exterior_receipt,
        saved_initial_state_bit_identical=True,
        target_current=float(target),
        flux_span=float(span),
    )

    def residual(state, operands):
        operator, external, target, span = operands
        mapped = gs.apply(
            state,
            external,
            operator,
            topology.TopologyClass.LIMITED,
            target,
            shadow=jnp.zeros_like(state, dtype=bool),
        )
        value = (state - mapped) / span
        empty = jnp.zeros((0,), state.dtype)
        magnitude = jnp.max(jnp.abs(state - mapped)) / jnp.maximum(
            jnp.max(jnp.abs(mapped)), 1e-30
        )
        return value, solve.ResidualInfo(
            magnitude,
            empty,
            empty,
            jnp.all(jnp.isfinite(mapped)),
            jnp.int32(topology.TopologyClass.LIMITED),
        )

    state = jnp.asarray(saved_state)
    operands = (operator, external, jnp.asarray(target), span)
    equation = jax.jit(residual)
    value, info = jax.block_until_ready(equation(state, operands))
    record_residual_reproduction(
        info.global_residual, saved_residual, str(jax.devices())
    )
    repeated, _ = jax.block_until_ready(equation(state, operands))
    merit = float(0.5 * solve._dot(value, value))
    record(
        "baseline",
        global_residual=float(info.global_residual),
        merit=merit,
        residual_l2=float(jnp.linalg.norm(value)),
        repeated_residual_bit_identical=bool(
            np.array_equal(np.asarray(value), np.asarray(repeated))
        ),
        repeated_residual_difference_l2=float(jnp.linalg.norm(repeated - value)),
    )
    policy = replace(ForwardSolvePolicy().solve, max_corrections=1)
    found = extract_direction(
        residual, state, operands, policy, has_aux=True, label="physical"
    )
    direction = jnp.asarray(found["direction"])
    assert float(jnp.linalg.norm(direction)) > 0

    @jax.jit
    def action(state, operands, direction):
        equations, linear, _ = jax.linearize(
            lambda point: residual(point, operands), state, has_aux=True
        )
        return equations, linear(direction)

    primal, tangent = jax.block_until_ready(action(state, operands, direction))
    linear_error = float(jnp.linalg.norm(primal + tangent))
    slope = float(solve._dot(primal, tangent))
    record(
        "independent-jvp",
        direction_norm_l2=float(jnp.linalg.norm(direction)),
        jvp_norm_l2=float(jnp.linalg.norm(tangent)),
        linear_residual_l2=linear_error,
        linear_relative_residual=linear_error / float(jnp.linalg.norm(primal)),
        merit_directional_derivative=slope,
        descent=slope < 0,
        extracted_slope=found["merit_directional_derivative"],
    )
    save_arrays(
        OUTPUT / "physical-action.npz",
        state=state,
        direction=direction,
        equations=primal,
        jvp=tangent,
    )
    differences = []
    for relative in RELATIVE_STEPS:
        row, derivative = finite_difference(
            equation, state, operands, direction, tangent, relative
        )
        row["finite_difference_merit_derivative"] = float(
            solve._dot(primal, derivative)
        )
        differences.append(row)
        record("finite-difference-" + str(relative), **row)
    record(
        "finite-difference-summary",
        definition=(
            "h = relative * norm(state,2) / norm(direction,2); "
            "relative error = norm(FD-Jp,2) / norm(Jp,2)"
        ),
        rows=differences,
    )

    merit_rows = []
    for index, alpha in enumerate(np.logspace(-8, -3, 30)):
        proposed = state + float(alpha) * direction
        trial, measured = jax.block_until_ready(equation(proposed, operands))
        trial_merit = float(0.5 * solve._dot(trial, trial))
        row = {
            "step_length": float(alpha),
            "merit": trial_merit,
            "merit_change": trial_merit - merit,
            "relative_merit_change": (trial_merit - merit) / merit,
            "global_residual": float(measured.global_residual),
            "map_valid": bool(measured.valid),
            "armijo_bound": merit + policy.armijo * float(alpha) * slope,
            "armijo_accepts": bool(measured.valid)
            and trial_merit <= merit + policy.armijo * float(alpha) * slope,
            "changed_state_entries": int(jnp.count_nonzero(proposed != state)),
            "residual_difference_l2": float(jnp.linalg.norm(trial - value)),
            "secant_slope": (trial_merit - merit) / float(alpha),
            "jvp_slope": slope,
            "relative_slope_error": abs((trial_merit - merit) / float(alpha) - slope)
            / abs(slope),
        }
        row["secant_departs"] = row["relative_slope_error"] > 0.05
        merit_rows.append(row)
        record("merit-trial-" + str(index), **row)
    record(
        "merit-summary",
        baseline_merit=merit,
        samples=merit_rows,
        best_step=min(merit_rows, key=lambda row: row["merit"]),
    )
    observe = observed_equation(residual, state, operands)
    base_snapshot = observe("base", state, value)
    repeated_snapshot = observe("base-repeat", state, value)
    repeated_changes = discrete_changes(base_snapshot, repeated_snapshot)
    assert not repeated_changes, repeated_changes
    mutated_snapshot = dict(base_snapshot)
    mutated_snapshot["support.included"] = base_snapshot["support.included"].copy()
    mutated_snapshot["support.included"][0] ^= True
    control_changes = discrete_changes(base_snapshot, mutated_snapshot)
    assert control_changes["support.included"]["changed_entries"] == 1
    record(
        "discrete-observer-control",
        repeated_changes=repeated_changes,
        deliberate_membership_flip=control_changes,
    )
    record(
        "observed-branches",
        scope=[
            "both topology qualification passes and their polish admission predicates",
            "null validity, root origins and selected axis/X-point/wall positions",
            "wall bracket and unit, connected cells and domain labels",
            "exact spline fit/fallback, vertex signs, participating and covered cells",
            "exact/local quadratic clip inclusion, boundary, saddle and vertex counts",
        ],
        limitations=(
            "Does not expose every arithmetic predicate inside the root-polish loops; "
            "unchanged reported decisions cannot prove global smoothness."
        ),
        departure_relative_slope_threshold=0.05,
        static_choices={
            "clip_mode": operator._active_support_clip_mode,
            "linear_moments": bool(operator.use_linear_moments),
            "declared_current_normalisation": True,
            "residual_shadow_all_false": True,
            "requested_topology": "LIMITED",
            "common_sol_closure_present": operator.source.common_sol is not None,
        },
    )

    def inspect_trial(label, proposed, plain):
        snapshot = observe(label, proposed, plain)
        changes = discrete_changes(base_snapshot, snapshot)
        changed_centres = []
        for key in changes:
            if key.startswith("local-clip-") and not key.endswith(".centres"):
                centre_key = key.rsplit(".", 1)[0] + ".centres"
                right, left = snapshot.get(key), base_snapshot.get(key)
                if right is not None and left is not None and right.shape == left.shape:
                    changed_rows = np.any(
                        (right != left).reshape(right.shape[0], -1), axis=1
                    )
                    changed_centres.extend(
                        snapshot[centre_key][changed_rows].reshape(-1, 2).tolist()
                    )
        record(
            label + "-discrete-changes",
            changes=changes,
            changed_local_clip_centres_rz=sorted(set(map(tuple, changed_centres)))[:32],
        )
        return changes

    for row in differences:
        h = row["direction_multiplier"]
        for side, sign in (("plus", 1), ("minus", -1)):
            proposed = state + sign * h * direction
            plain, _ = jax.block_until_ready(equation(proposed, operands))
            inspect_trial(
                "fd-" + side + "-" + str(row["relative_state_step"]), proposed, plain
            )
    for index, row in enumerate(merit_rows):
        proposed = state + row["step_length"] * direction
        plain, _ = jax.block_until_ready(equation(proposed, operands))
        inspect_trial("merit-" + str(index), proposed, plain)
    plot_discrimination(differences, merit_rows, merit, slope)
    record(
        "diagnosis-complete",
        full_solve_restarted=False,
        accepted_corrections=0,
        product_source_changed=False,
        samples=len(merit_rows),
    )
    JOURNAL.close()


if __name__ == "__main__":
    main()
