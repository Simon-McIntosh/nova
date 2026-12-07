"""Decide which WEST linear route fits the card without changing a value.

One process loads a persisted affine interaction, rebuilds the affine Newton
operands the production solve builds, and reports, on the first Newton system, the
Newton matrix's smallest eigenvalue and residual, whether the in-place Cholesky
route's definiteness guard accepts the matrix, the coefficient and probe-field
agreement of every route against the existing LU route (bars 1e-11 and 1e-12),
and each route's compiled live peak projected to the graded 8/40 shape.

All routes solve the same nonlinear problem from M = 0 at full drive, so a
difference between them is the route and not the machine state.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

from nova.jax.config import configure_dtypes

configure_dtypes()
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.scipy.linalg as jla  # noqa: E402
import numpy as np  # noqa: E402
from nova.biot import magnetisation as iron  # noqa: E402
from scripts.iron_graded_refinement.measure import west_inputs  # noqa: E402
from scripts.west_iron_linear.agreement import (  # noqa: E402
    COEFFICIENT_BAR,
    PROBE_BAR,
    verdict as route_verdict,
)
from scripts.west_iron_linear.measure import (  # noqa: E402
    _linear_problem,
    cholesky_capacity,
    factor_capacity,
    mesh_size,
    solve,
)

EIGHT_FORTY_UNKNOWNS = 70248
CARD_BYTES = 150755000000


def peak_bytes():
    stats = jax.devices()[0].memory_stats()
    if not stats:
        return 0
    return int(stats.get("peak_bytes_in_use", 0))


def one_norm(matrix):
    best = 0.0
    for start in range(0, matrix.shape[1], 2048):
        block = np.abs(np.asarray(matrix[:, start : start + 2048]))
        best = max(best, float(block.sum(axis=0).max()))
    return best


def inverse_one_norm(factor, dimension):
    estimate = 0.0
    x = jnp.full((dimension,), 1.0 / dimension)
    for _ in range(6):
        y = jla.lu_solve(factor, x, trans=1)
        z = jla.lu_solve(factor, jnp.sign(y))
        magnitude = jnp.abs(z)
        total = float(magnitude.sum())
        if total <= estimate:
            break
        estimate = total
        x = jnp.zeros((dimension,)).at[int(jnp.argmax(magnitude))].set(1.0)
    return estimate


def symmetric_newton_matrix(state, operands, metric, regularisation=0.0):
    """Assemble the symmetric Galerkin Newton matrix the Cholesky guard factors.

    The differential Newton matrix is Petrov-Galerkin, so its eigenproblem is
    not symmetric. The in-place Cholesky route factors the symmetric matrix
    ``B = a I - R G W`` instead. Definiteness of this matrix is exactly what
    the guard tests, so its smallest eigenvalue is the number the guard's
    verdict rests on, and its residual is a certificate independent of the
    factor.
    """
    local, root, transform, eigenvalues = iron._linear_cholesky_local(
        state, operands, metric
    )
    del local
    _, write, _, _ = iron._linear_cholesky_programs(state.device)
    dimension = int(state.size)
    count = int(metric.shape[0])
    column = iron._linear_cholesky_programs(state.device)[0]
    buffer = jax.jit(
        lambda: jnp.zeros((dimension, dimension), dtype=state.dtype),
        out_shardings=column,
    )()
    gain = operands[9] * iron._MU0 if len(operands) == 10 else jnp.zeros((2, count))
    shift = 1 + regularisation
    for start in range(0, count, 64):
        buffer = write(
            buffer,
            operands[0],
            root,
            transform,
            gain,
            shift,
            jnp.asarray(start),
            min(64, count - start),
        )
    return buffer, eigenvalues


def lanczos_smallest(matrix, steps=400, tolerance=1e-11, seed=20261205):
    """Smallest algebraic eigenvalue of a symmetric matrix by Lanczos.

    The device eigensolver is not available at this dimension, so the extreme
    eigenvalue is found by a Lanczos recurrence with full reorthogonalisation and
    its residual is measured explicitly for the returned Ritz pair. A small Ritz
    residual is a certificate that the pair is an eigenpair: it does not rely on
    an error estimate from the recurrence.

    ``||B||_2`` is the largest Ritz magnitude seen, so the convergence test is
    relative to the matrix scale rather than to the smallest eigenvalue, which is
    itself the quantity being measured.
    """
    dimension = int(matrix.shape[0])
    rng = np.random.default_rng(seed)
    vector = jnp.asarray(rng.standard_normal(dimension))
    vector = vector / jnp.linalg.norm(vector)
    basis = jnp.zeros((steps, dimension), dtype=matrix.dtype)
    basis = basis.at[0].set(vector)
    diagonal = np.zeros(steps)
    off_diagonal = np.zeros(max(steps - 1, 1))
    previous = jnp.zeros(dimension)
    beta = 0.0
    used = 0
    converged = False
    estimate = None
    for step in range(steps):
        product = matrix @ basis[step]
        alpha = float(jnp.dot(basis[step], product))
        diagonal[step] = alpha
        product = product - alpha * basis[step] - beta * previous
        for _ in range(2):
            product = product - (basis[: step + 1] @ product) @ basis[: step + 1]
        norm = float(jnp.linalg.norm(product))
        used = step + 1
        if step + 1 == steps:
            break
        off_diagonal[step] = norm
        previous = basis[step]
        beta = norm
        if norm < 1e-12:
            restart = jnp.asarray(
                np.random.default_rng(seed + step).standard_normal(dimension)
            )
            restart = restart - (basis[: step + 1] @ restart) @ basis[: step + 1]
            basis = basis.at[step + 1].set(restart / jnp.linalg.norm(restart))
            beta = 0.0
        else:
            basis = basis.at[step + 1].set(product / norm)
        if step % 4 == 0 or norm < tolerance * 1e-3:
            values, vectors = np.linalg.eigh(
                np.diag(diagonal[: step + 1])
                + np.diag(off_diagonal[:step], 1)
                + np.diag(off_diagonal[:step], -1)
            )
            estimate = abs(beta * vectors[-1, 0])
            scale = max(float(np.abs(values).max()), 1e-300)
            if step % 50 == 0:
                print(
                    "LANCZOS step "
                    + str(step + 1)
                    + " ritz "
                    + format(float(values[0]), ".9e")
                    + " estimate "
                    + format(estimate / scale, ".3e")
                    + " scale "
                    + format(scale, ".6e"),
                    flush=True,
                )
            if estimate <= tolerance * scale:
                converged = True
                break
    values, vectors = np.linalg.eigh(
        np.diag(diagonal[:used])
        + np.diag(off_diagonal[: used - 1], 1)
        + np.diag(off_diagonal[: used - 1], -1)
    )
    value = float(values[0])
    coefficients = jnp.asarray(vectors[:, 0])
    ritz = coefficients @ basis[:used]
    ritz = ritz / jnp.linalg.norm(ritz)
    acted = matrix @ ritz
    residual = float(jnp.linalg.norm(acted - value * ritz))
    largest = float(np.abs(values).max())
    return dict(
        method="Lanczos with full reorthogonalisation",
        eigenvalue=value,
        residual=residual,
        relative_residual=residual / max(largest, 1e-300),
        largest_ritz=largest,
        roundoff_floor=largest * float(np.finfo(np.float64).eps),
        steps=used,
        step_budget=steps,
        converged=converged,
        estimate=estimate,
        dimension=dimension,
    )


def shifted_smallest(
    matrix, sigma, scale, tolerance=1e-11, iterations=25, seed=20261207
):
    """Eigenvalue nearest ``sigma`` by inverse iteration on a shifted LU factor.

    Applying the shifted inverse concentrates the vector on the eigenvalue
    closest to the shift, so a shift placed at a Lanczos estimate of the bottom
    of the spectrum isolates the smallest eigenvalue even where the next one
    sits within a percent of it. The shift makes the system indefinite, so the
    factor is the general LU route rather than the Cholesky route being
    measured. A vanishing pivot raises, and the caller keeps the unrefined
    estimate.
    """
    dimension = int(matrix.shape[0])
    diagonal = jnp.arange(dimension)
    shifted = matrix.at[diagonal, diagonal].add(-sigma)
    factor = jla.lu_factor(shifted)
    jax.block_until_ready(factor[0])
    rng = np.random.default_rng(seed)
    vector = jnp.asarray(rng.standard_normal(dimension))
    vector = vector / jnp.linalg.norm(vector)
    value = None
    residual = None
    converged = False
    used = 0
    for iteration in range(iterations):
        solved = jla.lu_solve(factor, vector)
        vector = solved / jnp.linalg.norm(solved)
        acted = matrix @ vector
        value = float(jnp.dot(vector, acted))
        residual = float(jnp.linalg.norm(acted - value * vector))
        used = iteration + 1
        if iteration % 5 == 0 or residual <= tolerance * scale:
            print(
                "SHIFTED iteration "
                + str(used)
                + " eigenvalue "
                + format(value, ".12e")
                + " residual "
                + format(residual, ".3e")
                + " relative "
                + format(residual / scale, ".3e"),
                flush=True,
            )
        if residual <= tolerance * scale:
            converged = True
            break
    del factor, shifted
    return dict(
        method="shifted inverse iteration on a Lanczos estimate, general LU factor",
        shift=sigma,
        eigenvalue=value,
        residual=residual,
        relative_residual=residual / scale,
        scale=scale,
        roundoff_floor=scale * float(np.finfo(np.float64).eps),
        steps=used,
        step_budget=iterations,
        converged=converged,
        dimension=dimension,
    )


def matrix_scale(matrix, iterations=20, seed=20261206):
    """Estimate the largest eigenvalue magnitude of a symmetric matrix.

    A short power iteration from a random start gives the scale a residual is
    judged against, so a small residual can be read as convergence rather than
    a small number. The matrix is the guard's matrix, whose largest eigenvalue
    sits near one, so the estimate is settled in a handful of iterations.
    """
    dimension = int(matrix.shape[0])
    rng = np.random.default_rng(seed)
    vector = jnp.asarray(rng.standard_normal(dimension))
    vector = vector / jnp.linalg.norm(vector)
    for _ in range(iterations):
        product = matrix @ vector
        norm = float(jnp.linalg.norm(product))
        vector = product / norm
    return norm


def capacity_record(entry, unknowns, agreement, route):
    """Project one measured program set to the graded 8/40 shape.

    Every term a route retains while it factors is quadratic in the unknown
    count -- the interaction matrix, the Newton matrix and the factor -- so the
    projected peak is the measured live bytes scaled by the squared unknown
    ratio. The record states the basis it was measured on, because a route
    contributes different programs: the LU routes build the Newton matrix and
    keep the interaction resident while the Cholesky route builds its rows
    through the donated program and keeps the interaction resident too.
    """
    live = entry["compiled_live_bytes"]
    ratio = (EIGHT_FORTY_UNKNOWNS / unknowns) ** 2
    retained = sum(
        program.get("retained_interaction_bytes", 0)
        for program in (entry.get("programs") or {}).values()
    )
    return dict(
        measured_unknowns=unknowns,
        compiled_live_bytes=live,
        compiled_live_gb=live / 1e9,
        programs=entry.get("programs"),
        interaction_bytes=8 * unknowns**2,
        retained_interaction_bytes=retained,
        # Every route keeps the interaction the solve was given: none of the
        # factor programs donates it. Only where it is not among a program's
        # arguments is it added to that program's live figure, which is what
        # retained_interaction_bytes counts.
        interaction_resident=True,
        interaction_accounting="argument" if route == "combined" else "retained",
        basis=(
            "row construction and donated factor, interaction resident"
            if route == "cholesky"
            else "Newton-matrix construction and donated factor, interaction resident"
        ),
        projected=dict(
            unknowns=EIGHT_FORTY_UNKNOWNS,
            ratio=ratio,
            live_bytes=live * ratio,
            live_gb=live * ratio / 1e9,
            card_bytes=CARD_BYTES,
            card_gb=CARD_BYTES / 1e9,
            fits=bool(live * ratio < CARD_BYTES),
            shortfall_bytes=float(live * ratio - CARD_BYTES),
            shortfall_gb=float(live * ratio - CARD_BYTES) / 1e9,
            satisfies_coefficient_bar=bool(agreement.get("coefficient_pass", False)),
            satisfies_probe_bar=bool(agreement.get("probe_pass", False)),
        ),
    )


def spectrum(matrix, steps=400, cross_check=True):
    """Smallest eigenvalue of the symmetric Newton matrix and its residual."""
    scale = matrix_scale(matrix)
    record = dict(scale=scale, cross_check={})
    record["lanczos"] = lanczos_smallest(matrix, steps=steps)
    chosen = record["lanczos"]
    try:
        # A Ritz value overestimates the smallest eigenvalue by at most its
        # residual, so the shift is placed below that bound to put the
        # smallest eigenvalue nearer the shift than its neighbour.
        shift = max(chosen["eigenvalue"] - 2 * chosen["residual"], 0.0)
        record["shifted"] = shifted_smallest(matrix, shift, scale)
        refined = record["shifted"]
        # A Ritz value bounds the smallest eigenvalue from above, so a refined
        # eigenvalue above that bound is a different eigenpair and is refused.
        if refined["eigenvalue"] <= chosen["eigenvalue"] + 1e-9 * scale:
            chosen = refined
    except Exception as error:
        record["shifted_unavailable"] = dict(
            unavailable=type(error).__name__,
            message=str(error).splitlines()[0][:400],
        )
    record["matrix"] = "symmetric Galerkin Newton matrix B = a I - R G W"
    record["smallest_eigenvalue"] = chosen["eigenvalue"]
    record["residual"] = chosen["residual"]
    record["relative_residual"] = chosen["relative_residual"]
    record["roundoff_floor"] = chosen["roundoff_floor"]
    record["method"] = chosen["method"]
    record["converged"] = chosen["converged"]
    record["steps"] = chosen["steps"]
    record["step_budget"] = chosen["step_budget"]
    if cross_check:
        try:
            values, vectors = jnp.linalg.eigh(matrix, UPLO="L")
            jax.block_until_ready(values)
            reference = float(values[0])
            vector = vectors[:, 0]
            acted = matrix @ vector
            residual = float(jnp.linalg.norm(acted - reference * vector))
            record["cross_check"] = dict(
                method="symmetric eigendecomposition",
                eigenvalue=reference,
                residual=residual,
                difference=abs(reference - record["smallest_eigenvalue"]),
            )
        except Exception as error:
            record["cross_check"] = dict(
                method="symmetric eigendecomposition",
                unavailable=type(error).__name__,
                message=str(error).splitlines()[0][:400],
            )
    else:
        record["cross_check"] = dict(
            method="symmetric eigendecomposition",
            requested=False,
        )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", type=Path, required=True)
    parser.add_argument("--mesh", default="graded-16-80")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--routes", default="combined,split,cholesky")
    parser.add_argument("--eigen-steps", type=int, default=600)
    parser.add_argument("--eigen-cross-check", action="store_true")
    args = parser.parse_args()

    assert jax.config.jax_enable_x64
    jax.config.update("jax_enable_compilation_cache", False)
    device = jax.devices()[0]
    print(
        "device " + str(device.device_kind) + " x64 " + str(jax.config.jax_enable_x64)
    )
    print("module " + str(iron.__file__))

    inputs = west_inputs()
    size = mesh_size(args.mesh, inputs)
    interaction = iron.load_magnetisation_interaction(
        args.operator, region=inputs["region"], cell_size=size, basis="linear"
    )
    unknowns = int(interaction.matrix.shape[0])
    row = dict(
        mesh=args.mesh,
        operator=str(args.operator),
        operator_sha256=hashlib.sha256(Path(args.operator).read_bytes()).hexdigest(),
        geometry_digest=interaction.geometry_digest,
        unknowns=unknowns,
        tolerance=args.tolerance,
        bars=dict(coefficient=COEFFICIENT_BAR, probe=PROBE_BAR),
        forward_row_bytes=EIGHT_FORTY_UNKNOWNS**2 * 8,
        card_bytes=CARD_BYTES,
        completed=False,
    )
    args.output.write_text(json.dumps(row, indent=2) + "\n")

    def save():
        args.output.write_text(json.dumps(row, indent=2) + "\n")

    operands, metric, scale, geometry = _linear_problem(inputs, size, interaction)
    del scale
    state = jnp.zeros(int(operands[1].size), dtype=jnp.float64)
    dimension = int(state.size)

    try:
        guard = dict(attempted=True, accepted=None, message=None)
        try:
            iron._linear_cholesky_factor(state, operands, metric, jnp.asarray(0.0))
            guard["accepted"] = True
        except ValueError as error:
            guard["accepted"] = False
            guard["message"] = str(error)
        row["guard"] = guard
        print("GUARD " + json.dumps(guard), flush=True)
    except Exception as error:
        row["guard"] = dict(
            attempted=True, error=type(error).__name__, message=str(error)[:800]
        )
        print(
            "GUARD_ERROR " + type(error).__name__ + " " + str(error)[:300], flush=True
        )
    save()
    gc.collect()

    routes = [name for name in args.routes.split(",") if name]
    coefficients = {}
    for route in routes:

        def captured(result, route=route):
            coefficients[route] = np.asarray(result.linear_coefficients).copy()

        try:
            entry = solve(
                inputs,
                size,
                interaction,
                factorisation=route,
                observe_solution=captured,
                tolerance=args.tolerance,
            )
        except ValueError as error:
            row[route] = dict(
                finished=False, error=type(error).__name__, message=str(error)[:800]
            )
            print(route + ": refused " + str(error)[:300], flush=True)
        except Exception as error:
            row[route] = dict(
                finished=False, error=type(error).__name__, message=str(error)[:800]
            )
            print(
                route + ": failed " + type(error).__name__ + " " + str(error)[:300],
                flush=True,
            )
        else:
            entry["peak_bytes_in_use"] = peak_bytes()
            entry["new_peak_levels"] = [
                phase["after"]["peak_bytes_in_use"]
                for phase in entry["memory_phases"]
                if phase.get("after")
                and phase.get("before")
                and phase["after"]["peak_bytes_in_use"]
                > phase["before"]["peak_bytes_in_use"]
            ]
            entry.pop("memory_phases", None)
            row[route] = entry
            print(
                route
                + ": converged "
                + str(entry["converged"])
                + " iterations "
                + str(entry["iterations"])
                + " residual "
                + format(entry["residual_history"][-1], ".3e")
                + " peak "
                + format(entry["peak_bytes_in_use"] / 1e9, ".3f")
                + " GB",
                flush=True,
            )
        save()
        gc.collect()

    reference = "combined"
    agreements = {}
    if reference in coefficients:
        for route in routes:
            if route == reference or route not in coefficients:
                continue
            agreements[route] = route_verdict(
                dict(
                    coefficients=coefficients[reference],
                    fields=row[reference]["field_T"],
                ),
                dict(coefficients=coefficients[route], fields=row[route]["field_T"]),
            )
            print(
                "AGREEMENT "
                + route
                + " vs "
                + reference
                + " "
                + json.dumps(agreements[route]),
                flush=True,
            )
    row["route_agreement"] = agreements
    save()

    cells = iron._mesh(inputs["region"], size)
    capacity = {}
    for route in ("combined", "split", "cholesky"):
        try:
            if route == "cholesky":
                # The in-place Cholesky route keeps the interaction resident
                # and builds its rows through the donated program, so its
                # factor is measured beside that row construction, not as a
                # bare factor on an n-by-n buffer.
                entry = cholesky_capacity(cells)
            else:
                entry = factor_capacity(cells, geometry, inputs, factorisation=route)
        except Exception as error:
            capacity[route] = dict(unavailable=str(error)[:400])
            continue
        capacity[route] = capacity_record(
            entry, unknowns, agreements.get(route, {}), route
        )
    row["capacity"] = capacity
    save()
    summary = {}
    for key in capacity:
        if "projected" not in capacity[key]:
            summary[key] = dict(unavailable=capacity[key].get("unavailable"))
            continue
        summary[key] = dict(
            measured_gb=capacity[key]["compiled_live_gb"],
            projected_gb=capacity[key]["projected"]["live_gb"],
            fits=capacity[key]["projected"]["fits"],
            shortfall_gb=capacity[key]["projected"]["shortfall_gb"],
        )
    print("CAPACITY " + json.dumps(summary), flush=True)
    del cells
    gc.collect()

    try:
        matrix = iron._linear_jacobian(state, operands, jnp.asarray(0.0))
        jax.block_until_ready(matrix)
        factor = jla.lu_factor(matrix)
        norm = one_norm(matrix)
        inverse = inverse_one_norm(factor, dimension)
        asymmetric = jnp.linalg.norm(matrix - matrix.mT)
        jax.block_until_ready(asymmetric)
        row["differential_operator"] = dict(
            one_norm=norm,
            inverse_one_norm=inverse,
            condition_estimate=norm * inverse,
            symmetry_defect=float(asymmetric) / max(norm, 1e-300),
            finite=bool(jnp.all(jnp.isfinite(matrix))),
            note=(
                "Petrov-Galerkin: its eigenproblem is not symmetric, so the "
                "guard's question is asked of the symmetric matrix below"
            ),
        )
        print(
            "JACOBIAN_DIFFERENTIAL " + json.dumps(row["differential_operator"]),
            flush=True,
        )
        del factor, matrix
    except Exception as error:
        row["differential_operator"] = dict(
            error=type(error).__name__, message=str(error)[:800]
        )
        print("JACOBIAN_ERROR " + type(error).__name__, flush=True)
    save()
    gc.collect()

    try:
        symmetric, local_eigenvalues = symmetric_newton_matrix(state, operands, metric)
        jax.block_until_ready(symmetric)
        eigen = spectrum(symmetric, args.eigen_steps, args.eigen_cross_check)
        local = np.asarray(local_eigenvalues)
        eigen.update(
            differential_eigenvalue_minimum=float(local.min()),
            differential_eigenvalue_minimum_row=int(np.argmin(local.min(axis=1))),
            local_cells=int(local.shape[0]),
            margin=abs(eigen["smallest_eigenvalue"])
            / max(eigen["roundoff_floor"], 1e-300),
        )
        row["spectrum"] = eigen
        row["peak_after_spectrum_bytes"] = peak_bytes()
        print("SPECTRUM " + json.dumps(eigen), flush=True)
        del symmetric
    except Exception as error:
        row["spectrum"] = dict(error=type(error).__name__, message=str(error)[:800])
        print(
            "SPECTRUM_ERROR " + type(error).__name__ + " " + str(error)[:300],
            flush=True,
        )
    save()
    gc.collect()

    row["completed"] = True
    save()
    del operands, metric, interaction
    gc.collect()
    print("PEAK_FINAL " + format(peak_bytes() / 1e9, ".3f") + " GB", flush=True)


if __name__ == "__main__":
    main()
