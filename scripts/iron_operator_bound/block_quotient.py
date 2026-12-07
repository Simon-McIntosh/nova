"""Solve the largest metric-weighted quotient with a monitored Lanczos solve.

The persisted instrument calls ARPACK with a 48-vector basis and stops only when
the eigenpair reaches its tolerance. On the span-scaled operator that call ran
for eight hours without a reading: the largest eigenvalues sit in a cluster of
near-equal values, so separating the top one from its neighbours needs far more
Krylov directions than the restarted basis keeps. A LOBPCG block was tried
first and stalled too, at a metric residual near 1e-4, because the block loses
orthogonality in the cell metric, whose scale varies by many orders across the
mesh.

This module keeps one unreduced Lanczos basis of several hundred directions,
reorthogonalises every step so the basis orthogonality does not degrade, and
reports the top Ritz value, the metric-weighted residual and the iteration count
after every checkpoint. The iteration cap and the tolerance are arguments and
are recorded beside the answer. A solve that reaches the cap without meeting
the tolerance still reports the largest value it reached with that value's
residual: the Rayleigh quotient is a lower bound on the largest eigenvalue and
the residual bounds the gap to it, so a value whose residual fits under the
bound is the answer.

When the largest eigenvalues sit closer to the bound than the residual can
resolve, ``--mode certify`` decides the question instead: the bound holds
exactly when ``mu0 I - Q^{1/2} G Q^{-1/2}`` is positive definite, and a Cholesky
factorization of that matrix succeeds exactly when it is. Inverse iteration
through the factor then gives its smallest eigenvalue to near machine
precision, and so the largest quotient ``1 - lambda_min / mu0``.

    python scripts/iron_operator_bound/block_quotient.py --mode bound \
        --label graded-16-80 --operator <operator.npy> --output <dir>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

from nova.biot import magnetisation as iron  # noqa: E402
from scripts.iron_operator_bound import persisted as instrument  # noqa: E402

assert jax.config.jax_enable_x64

METHOD = "lanczos-full-reorthogonalised"


def metric_reading(source, value, witness):
    """Return one eigenpair's quotient and metric-weighted residual.

    ``value`` is an eigenvalue of the symmetric reduction
    ``Q^{1/2} G Q^{-1/2}``; ``witness`` is the corresponding vector in the
    state's own scaling. The residual is normalised the way the persisted
    instrument normalises it, so a number here is comparable with a stored
    receipt for the same operator.
    """
    weighted = source["metric_action"](witness)
    action = source["state_action"](witness)
    return dict(
        quotient=value / iron._MU0,
        residual=float(
            np.linalg.norm(action - value * weighted)
            / (abs(value) * np.linalg.norm(weighted))
        ),
        witness=witness,
        value=value,
        metric_quadratic=float(weighted @ witness),
    )


def reading(source, basis, diagonal, off, take):
    """Return the largest ``take`` Ritz pairs of the current Krylov space.

    Each Ritz pair is returned in the state's own scaling, so the quotient and
    the residual are the numbers the persisted instrument reports for the same
    operator: the top value is a lower bound on the largest quotient and its
    residual bounds how far above it the true largest can be.
    """
    count = diagonal.size
    top = min(take, count)
    values, vectors = eigh_tridiagonal(
        diagonal,
        off,
        select="i",
        select_range=(count - top, count - 1),
    )
    pairs = []
    for index in range(top - 1, -1, -1):
        witness = source["deflate"](basis @ vectors[:, index])
        pairs.append(metric_reading(source, float(values[index]), witness))
    return pairs


def solve(
    source,
    *,
    size=400,
    tolerance=1e-8,
    maxiter=800,
    every=20,
    cluster=8,
    seed=20261203,
    label="solve",
    record=None,
):
    """Return the largest eigenpair of the symmetric action, monitored.

    The basis grows by one direction per iteration until the cap is reached or
    the top Ritz pair meets ``tolerance``; no restart discards accumulated
    directions. A checkpoint every ``every`` iterations prints the top Ritz
    value, its metric residual, the iteration count and the elapsed seconds, so
    a solve that is converging slowly is visible in its own log rather than
    silent.
    """
    dimension = source["dimension"]
    action = source["symmetric_action"]
    rng = np.random.default_rng(seed)
    capacity = max(size, 2, cluster + 1)
    basis = np.empty((dimension, capacity), dtype=np.float64)
    basis[:, 0] = rng.normal(size=dimension)
    basis[:, 0] /= np.linalg.norm(basis[:, 0])
    diagonal = np.zeros(capacity)
    off = np.zeros(capacity)
    history = []
    top = None
    total = 0
    began = time.monotonic()
    while total < maxiter and total < capacity - 1:
        step = total
        moved = action(basis[:, step])
        alpha = float(basis[:, step] @ moved)
        diagonal[step] = alpha
        moved -= alpha * basis[:, step]
        if step > 0:
            moved -= off[step - 1] * basis[:, step - 1]
        # Full reorthogonalisation, twice: the cell metric is badly scaled, so
        # a loss of orthogonality in the basis would fabricate Ritz values.
        active = basis[:, : step + 1]
        for _ in range(2):
            moved -= active @ (active.T @ moved)
        beta = float(np.linalg.norm(moved))
        off[step] = beta
        total = step + 1
        if beta <= 1e-14 * max(abs(alpha), 1.0):
            print(f"# {label} invariant subspace at {total}", flush=True)
            break
        basis[:, step + 1] = moved / beta
        if total % every == 0:
            top = reading(
                source, basis[:, :total], diagonal[:total], off[: total - 1], 1
            )[0]
            history.append(
                dict(
                    iteration=total,
                    ritz=top["quotient"],
                    residual=top["residual"],
                    seconds=round(time.monotonic() - began, 1),
                )
            )
            print(
                f"# {label} iteration {total}: ritz {top['quotient']:.12f} "
                f"residual {top['residual']:.3e} seconds "
                f"{history[-1]['seconds']}",
                flush=True,
            )
            if record is not None:
                record(history[-1])
            if top["residual"] <= tolerance:
                break
    span = total
    pairs = reading(
        source, basis[:, :span], diagonal[:span], off[: span - 1], min(cluster, span)
    )
    top = pairs[0]
    history.append(
        dict(
            iteration=total,
            ritz=top["quotient"],
            residual=top["residual"],
            seconds=round(time.monotonic() - began, 1),
        )
    )
    print(
        f"# {label} final iteration {total}: ritz {top['quotient']:.12f} "
        f"residual {top['residual']:.3e}",
        flush=True,
    )
    return dict(
        value=top["value"],
        maximum=top["quotient"],
        rayleigh=instrument.quotient(source, top["witness"]),
        witness=top["witness"],
        metric_quadratic=top["metric_quadratic"],
        residual=top["residual"],
        converged=bool(top["residual"] <= tolerance),
        iterations=total,
        size=size,
        tolerance=tolerance,
        maxiter=maxiter,
        history=history,
        cluster=[
            dict(quotient=pair["quotient"], residual=pair["residual"]) for pair in pairs
        ],
        seconds=time.monotonic() - began,
    )


CERTIFY_METHOD = "psd-cholesky-inverse-iteration"


def reduced_matrix(source):
    """Return ``Q^{1/2} G Q^{-1/2}`` as a dense symmetric matrix.

    The square roots are block diagonal, six by six per cell, so the two
    products are sparse-times-dense and cost a few seconds. The result is the
    same operator ``symmetric_action`` applies one vector at a time, which is
    what makes a factorization of it decisive for the bound.
    """
    from scipy.sparse import coo_matrix

    dimension = source["dimension"]
    position = np.asarray(source["position"]).reshape(-1, 6)
    root = np.asarray(source["root_blocks"], dtype=np.float64).reshape(-1, 6)
    inverse = np.asarray(source["inverse_blocks"], dtype=np.float64).reshape(-1, 6)
    rows = np.repeat(position, 6, axis=1).reshape(-1)
    columns = np.tile(position, (1, 6)).reshape(-1)
    shape = (dimension, dimension)
    left = coo_matrix((root.reshape(-1), (rows, columns)), shape=shape).tocsr()
    right = coo_matrix((inverse.reshape(-1), (rows, columns)), shape=shape).tocsr()
    product = np.asarray(left @ np.asarray(source["operator"], dtype=np.float64))
    product = np.asarray(product @ right)
    # Symmetrise in place: at the finer WEST meshes the reduced operator is tens
    # of gigabytes, and the out-of-place expression would hold three copies of
    # it while the factored matrix is allocated beside them.
    product += product.T
    product *= 0.5
    return product


def certify(
    source,
    *,
    iterations=10,
    seed=20261203,
    label="certify",
    record=None,
    shift_high=None,
    bisections=0,
):
    """Decide the bound by factoring ``mu0 I - Q^{1/2} G Q^{-1/2}``.

    The largest quotient is at or below one exactly when that matrix is
    positive semidefinite, and a Cholesky factorization succeeds exactly when
    it is positive definite. Rounding perturbs the factored matrix by
    ``O(n eps ||A||)``, which for this operator is near ``1e-17`` against a
    smallest eigenvalue of order ``1e-13``, so the sign is decided with four
    orders of margin rather than by a residual that has to fall below the gap
    to the bound. Inverse iteration through the factor then gives the smallest
    eigenvalue to near machine precision, and hence the largest quotient
    ``1 - lambda_min / mu0`` with the witness and its metric residual.

    A matrix that fails at zero says the bound is broken but not by how much,
    so ``shift_high`` and ``bisections`` bound the magnitude: the factor is
    retried at positive shifts, halving the interval between the largest shift
    that still fails and the smallest that succeeds. That interval brackets
    ``-lambda_min``, and inverse iteration on the final shifted factor reads it
    precisely, because the shift now sits within the bracket of the eigenvalue
    nearest zero and every other eigenvalue is far away.
    """
    from scipy.linalg import cho_solve

    dimension = source["dimension"]
    omega = float(iron._MU0)
    began = time.monotonic()
    reduced = reduced_matrix(source)
    np.multiply(reduced, -1.0, out=reduced)
    diagonal = np.arange(dimension)
    reduced[diagonal, diagonal] += omega
    build_seconds = time.monotonic() - began
    print(f"# {label} reduced operator built in {build_seconds:.1f} s", flush=True)
    shifted = reduced
    shift = 0.0
    bracket = None
    factored = time.monotonic()
    try:
        factor = np.linalg.cholesky(shifted)
    except np.linalg.LinAlgError as error:
        print(
            f"# {label} the reduced operator is not positive definite: {error}",
            flush=True,
        )
        if shift_high is None:
            return dict(
                method=CERTIFY_METHOD,
                holds=False,
                detail=str(error),
                dimension=dimension,
                build_seconds=build_seconds,
                cholesky_seconds=time.monotonic() - factored,
                seconds=time.monotonic() - began,
            )
        low, high = 0.0, float(shift_high)
        while True:
            shifted[diagonal, diagonal] += high - shift
            shift = high
            try:
                factor = np.linalg.cholesky(shifted)
                break
            except np.linalg.LinAlgError:
                print(
                    f"# {label} shift {high:.6e} is not positive definite either;"
                    " doubling it",
                    flush=True,
                )
                low = high
                high *= 2.0
        print(f"# {label} shift {shift:.6e} is positive definite", flush=True)
        for probe in range(1, bisections + 1):
            middle = 0.5 * (low + high)
            shifted[diagonal, diagonal] += middle - shift
            shift = middle
            try:
                factor = np.linalg.cholesky(shifted)
                high = middle
                verdict = "positive definite"
            except np.linalg.LinAlgError:
                low = middle
                verdict = "not positive definite"
            print(
                f"# {label} bisection {probe}: shift {middle:.6e} {verdict}",
                flush=True,
            )
        if shift != high:
            # With no bisection the factor above already sits at this shift.
            shifted[diagonal, diagonal] += high - shift
            shift = high
            factor = np.linalg.cholesky(shifted)
        bracket = [low, high]
        cholesky_seconds = time.monotonic() - factored
        print(
            f"# {label} the largest quotient lies in"
            f" [{1.0 + low / omega:.15f}, {1.0 + high / omega:.15f}]:"
            " shifts below the smallest eigenvalue fail to factor",
            flush=True,
        )
    else:
        cholesky_seconds = time.monotonic() - factored
        print(
            f"# {label} cholesky succeeded in {cholesky_seconds:.1f} s:"
            " the bound holds",
            flush=True,
        )
    del diagonal
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dimension)
    vector /= np.linalg.norm(vector)
    floor = dimension * np.finfo(np.float64).eps * omega
    history = []
    value = 0.0
    residual = np.inf
    for step in range(1, iterations + 1):
        vector = cho_solve((factor, True), vector)
        vector /= np.linalg.norm(vector)
        acted = shifted @ vector
        value = float(vector @ acted)
        residual = float(np.linalg.norm(acted - value * vector))
        smallest = value - shift
        history.append(
            dict(
                iteration=step,
                lambda_min=smallest,
                quotient=1.0 - smallest / omega,
                residual=residual,
                seconds=round(time.monotonic() - began, 1),
            )
        )
        print(
            f"# {label} iteration {step}: lambda {smallest:.9e} "
            f"quotient {1.0 - smallest / omega:.15f} residual {residual:.3e}",
            flush=True,
        )
        if record is not None:
            record(history[-1])
        if residual <= 1e-13 * abs(value):
            break
    pair = metric_reading(source, omega - smallest, source["deflate"](vector))
    row = dict(
        method=CERTIFY_METHOD,
        holds=bool(smallest > 0.0),
        detail="the reduced operator is positive definite"
        if smallest > 0.0
        else "the reduced operator is indefinite: the largest quotient is above one",
        dimension=dimension,
        lambda_min=smallest,
        lambda_min_residual=residual,
        shift=shift,
        shift_bracket=bracket,
        roundoff_floor=floor,
        margin=abs(smallest) / floor,
        maximum=1.0 - smallest / omega,
        rayleigh=instrument.quotient(source, pair["witness"]),
        eigen_residual=pair["residual"],
        metric_quadratic=pair["metric_quadratic"],
        iterations=len(history),
        history=history,
        build_seconds=build_seconds,
        cholesky_seconds=cholesky_seconds,
        seconds=time.monotonic() - began,
    )
    return dict(row, witness=pair["witness"])


GATE_TOLERANCE = 1e-8


def gate_check(size=0.04, *, seed=4, basis=500, tolerance=1e-10):
    """Compare the monitored solve against the owner's dense spectrum.

    The gate shell is small enough for the owner's dense solve, so a reading
    that disagrees with it means the solver, not the operator, is what moved.
    """
    region = iron.gate_shell()
    cells = iron._mesh(region, size)
    geometry = iron.linear_magnetisation_geometry(cells.polygons)
    operator, _ = iron.linear_galerkin_cell_interaction(cells.polygons, plan=iron._PLAN)
    owner = iron.galerkin_spectrum(cells, operator, basis="linear", witness=True)
    gram = np.asarray(geometry["gram"])
    metric = instrument.gram_metric(gram)
    count = len(cells.polygons)
    source = dict(
        label="gate-shell",
        cells=cells,
        geometry=geometry,
        count=count,
        dimension=6 * count,
        gram=gram,
        metric=metric,
        position=instrument.layout(count),
        root=instrument.symmetric_square_root(metric),
        matrix=np.asarray(operator),
        geometry_digest="gate-shell",
        load_seconds=0.0,
    )
    source["inverse"] = np.linalg.inv(source["root"])
    instrument.stage(source)
    peak = solve(
        source,
        size=basis,
        tolerance=tolerance,
        maxiter=basis,
        every=10,
        seed=seed,
        label="gate-shell",
    )
    certified = certify(source, iterations=12, label="gate-shell-certify")
    row = dict(
        cells=count,
        unknowns=source["dimension"],
        owner_maximum=owner["maximum"],
        block_maximum=peak["maximum"],
        block_residual=peak["residual"],
        relative_difference=abs(peak["maximum"] - owner["maximum"])
        / abs(owner["maximum"]),
        converged=peak["converged"],
        iterations=peak["iterations"],
        certify_holds=certified["holds"],
        certify_maximum=certified.get("maximum"),
        certify_residual=certified.get("eigen_residual"),
        certify_difference=(
            abs(certified["maximum"] - owner["maximum"]) / abs(owner["maximum"])
            if certified["holds"]
            else None
        ),
    )
    row["passes"] = bool(
        row["relative_difference"] <= GATE_TOLERANCE
        and row["block_residual"] <= GATE_TOLERANCE
        and row["certify_difference"] is not None
        and row["certify_difference"] <= GATE_TOLERANCE
    )
    return row


def carrying_bound(output, label):
    """Return the most converged receipt and witness on disk, if there is one.

    A certificate's witness comes through a factorization and inverse
    iteration, so it carries a far smaller residual than the monitored solve's
    and is the one a localisation should split when both readings exist.
    """
    for prefix in ("certify", "bound"):
        receipt = output / f"{prefix}-{label}.json"
        witness = output / f"{prefix}-{label}-witness.npy"
        if receipt.exists() and witness.exists():
            return json.loads(receipt.read_text()), np.load(witness)
    return None, None


def record_bound(label, inputs, output, *, operator, size, tolerance, maxiter):
    """Write one operator's largest quotient and the solve's own record."""
    source = instrument.stage(instrument.load(label, inputs, operator))

    def note(checkpoint):
        # A job cancelled at its time limit still leaves the largest value it
        # reached on disk, not only in the log.
        instrument.write(
            output / f"partial-bound-{label}.json",
            dict(
                method=METHOD,
                size=size,
                tolerance=tolerance,
                maxiter=maxiter,
                operator_path=str(operator),
                **checkpoint,
            ),
        )

    peak = solve(
        source,
        size=size,
        tolerance=tolerance,
        maxiter=maxiter,
        label=f"bound-{label}",
        record=note,
    )
    np.save(output / f"bound-{label}-witness.npy", peak["witness"])
    row = dict(source["row"])
    row.update(
        method=METHOD,
        size=size,
        tolerance=tolerance,
        maxiter=maxiter,
        iterations=peak["iterations"],
        converged=peak["converged"],
        maximum=peak["maximum"],
        rayleigh=peak["rayleigh"],
        eigen_residual=peak["residual"],
        metric_quadratic=peak["metric_quadratic"],
        cluster=peak["cluster"],
        history=peak["history"],
        eigen_seconds=peak["seconds"],
    )
    instrument.write(output / f"bound-{label}.json", row)
    return source, peak


def record_certify(
    label,
    inputs,
    output,
    *,
    operator,
    iterations,
    shift_high=None,
    bisections=0,
):
    """Write the Cholesky certificate and the largest quotient it yields."""
    source = instrument.stage(instrument.load(label, inputs, operator))

    def note(checkpoint):
        # A job cancelled at its time limit keeps the trajectory it reached.
        instrument.write(
            output / f"partial-certify-{label}.json",
            dict(
                method=CERTIFY_METHOD,
                operator_path=str(operator),
                **checkpoint,
            ),
        )

    result = certify(
        source,
        iterations=iterations,
        label=f"certify-{label}",
        record=note,
        shift_high=shift_high,
        bisections=bisections,
    )
    row = dict(source["row"])
    row.update(
        iteration_limit=iterations,
        **{key: value for key, value in result.items() if key != "witness"},
    )
    if "witness" in result:
        np.save(output / f"certify-{label}-witness.npy", result["witness"])
    instrument.write(output / f"certify-{label}.json", row)
    return row


def record_localise(label, inputs, output, *, operator, size, tolerance, maxiter):
    """Write the cells and near pairs carrying the bound's witness.

    The witness is read from the bound receipt rather than re-solved: the same
    operator and the same instrument produced it, and a second solve would
    spend the job's time to reproduce the number it already has.
    """
    bound_row, witness = carrying_bound(output, label)
    if bound_row is None:
        _, peak = record_bound(
            label,
            inputs,
            output,
            operator=operator,
            size=size,
            tolerance=tolerance,
            maxiter=maxiter,
        )
        bound_row, witness = carrying_bound(output, label)
    source = instrument.stage(instrument.load(label, inputs, operator))
    split = instrument.localise(source, witness)
    carrying = [entry["cell"] for entry in split["cells"]]
    row = dict(bound_row)
    row.update(
        method=METHOD,
        localisation=split,
        carrying=instrument.cell_aspects(source["cells"], carrying),
        pairs=instrument.edge_atom_report(source, split["cells"]),
    )
    instrument.write(output / f"localise-{label}.json", row)
    return row


def record_control(
    label, inputs, output, *, operator, size, tolerance, maxiter, plant=0.05
):
    """Write the planted control's lift, solved by the same monitored method.

    The baseline is the bound solve already on disk: planting a term along its
    witness is only meaningful against the pair the solve returned, so reusing
    that pair keeps the control and the measurement on one eigenvector.
    """
    bound_row, witness = carrying_bound(output, label)
    if bound_row is None:
        record_bound(
            label,
            inputs,
            output,
            operator=operator,
            size=size,
            tolerance=tolerance,
            maxiter=maxiter,
        )
        bound_row, witness = carrying_bound(output, label)
    source = instrument.stage(instrument.load(label, inputs, operator))
    baseline = float(bound_row["maximum"])
    planted = instrument.plant(np.asarray(source["operator"]), source, witness)
    perturbed = instrument.stage(dict(source, matrix=planted))
    peak = solve(
        perturbed,
        size=size,
        tolerance=tolerance,
        maxiter=maxiter,
        label=f"control-planted-{label}",
    )
    row = dict(perturbed["row"])
    row.update(
        method=METHOD,
        size=size,
        tolerance=tolerance,
        maxiter=maxiter,
        iterations=peak["iterations"],
        converged=peak["converged"],
        control="rank-one term planted along the operator's top direction",
        plant=plant,
        baseline=baseline,
        maximum=peak["maximum"],
        lift=peak["maximum"] - baseline,
        lift_expected=plant,
        eigen_residual=peak["residual"],
        baseline_residual=bound_row.get("eigen_residual"),
        cluster=peak["cluster"],
        history=peak["history"],
    )
    instrument.write(output / f"control-{label}.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("check", "bound", "certify", "localise", "control"),
        required=True,
    )
    parser.add_argument("--label", default="graded-16-80")
    parser.add_argument("--operator", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=400)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=800)
    parser.add_argument("--every", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--shift-high",
        type=float,
        help="a positive shift at which the reduced operator is expected to factor",
    )
    parser.add_argument("--bisections", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "check":
        row = gate_check()
        instrument.write(args.output / "block-check.json", row)
        if not row["passes"]:
            raise SystemExit(
                "the monitored solve disagrees with the owner's dense spectrum: "
                f"relative difference {row['relative_difference']:.3e}, "
                f"residual {row['block_residual']:.3e}"
            )
        return
    from scripts.iron_graded_refinement.measure import west_inputs

    inputs = west_inputs()
    if args.mode == "bound":
        record_bound(
            args.label,
            inputs,
            args.output,
            operator=args.operator,
            size=args.size,
            tolerance=args.tolerance,
            maxiter=args.maxiter,
        )
    elif args.mode == "certify":
        record_certify(
            args.label,
            inputs,
            args.output,
            operator=args.operator,
            iterations=args.iterations,
            shift_high=args.shift_high,
            bisections=args.bisections,
        )
    elif args.mode == "localise":
        record_localise(
            args.label,
            inputs,
            args.output,
            operator=args.operator,
            size=args.size,
            tolerance=args.tolerance,
            maxiter=args.maxiter,
        )
    else:
        record_control(
            args.label,
            inputs,
            args.output,
            operator=args.operator,
            size=args.size,
            tolerance=args.tolerance,
            maxiter=args.maxiter,
        )


if __name__ == "__main__":
    main()
