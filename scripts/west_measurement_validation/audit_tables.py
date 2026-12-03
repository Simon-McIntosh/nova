"""Write the per-group fits and the probe-arm scores the fragment reports.

Two claims in the evidence fragment are tables rather than single numbers, and
both are re-derivable from a completed run without re-solving the iron:

``groups``
    the coefficient each coil group's own iron field asks of the measurement,
    fitted twice: with the as-built air arm (``measured = air + offset + c
    iron``, the document's model) and with a free gain on the air arm
    (``measured = offset + g air + c iron``).  The first is the receipt's own
    ``groups.coefficients`` and is asserted equal to it here; the second is the
    column that shows the iron coefficient collapsing once the coil response is
    free.
``projection``
    the air arm scored under the stored probe orientation, under a component
    swap and under a negation, so the projection convention is pinned by a
    recorded number rather than by an assertion.

Run it against a completed group receipt::

    python -m scripts.west_measurement_validation.audit_tables \\
        --groups <run>/work/sign/groups-0.08/receipt.json \\
        --output <run>/work/sign/audit-tables.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

from scripts.west_measurement_validation import inputs, measure, sign_audit  # noqa: E402


def gain_fit(measured, air, field):
    """Fit measured = offset + g air + c field and report the pair's errors."""
    design = np.column_stack((np.ones(len(measured)), air, field))
    coefficients, _, _, _ = np.linalg.lstsq(design, measured, rcond=None)
    residual = measured - design @ coefficients
    degrees = len(measured) - design.shape[1]
    variance = float(residual @ residual) / degrees
    covariance = variance * np.linalg.inv(design.T @ design)
    error = np.sqrt(np.diag(covariance))
    return dict(
        offset=float(coefficients[0]),
        gain=float(coefficients[1]),
        slope=float(coefficients[2]),
        offset_error=float(error[0]),
        gain_error=float(error[1]),
        slope_error=float(error[2]),
        rms_mT=float(np.sqrt(np.mean(residual**2)) * 1e3),
        sigma_to_minus_one=float((coefficients[2] + 1.0) / error[2]),
        sigma_to_zero=float(coefficients[2] / error[2]),
    )


def group_table(record):
    """Return both per-group fits, keyed by group label."""
    measured = np.array(record["vectors"]["measured"], dtype=np.float64)
    air = np.array(record["vectors"]["air"], dtype=np.float64)
    rows = {}
    for label, values in record["groups"]["vectors"].items():
        field = np.array(values, dtype=np.float64)
        as_built = sign_audit.coefficient(measured, air, field)
        stored = record["groups"]["coefficients"][label]
        for key in ("slope", "slope_error", "offset", "rms_mT"):
            if not np.isclose(as_built[key], stored[key], rtol=0, atol=1e-12):
                raise SystemExit(
                    f"{label}: the recomputed {key} {as_built[key]!r} does not "
                    f"match the receipt's {stored[key]!r}"
                )
        joint = gain_fit(measured, air, field)
        rows[label] = dict(
            as_built=as_built,
            gain_fitted=joint,
            sigma_to_minus_one=float(
                (-1.0 - as_built["slope"]) / as_built["slope_error"]
            ),
            sigma_to_zero=float(as_built["slope"] / as_built["slope_error"]),
        )
    return rows


def projection_arms(measured, diagnostics):
    """Score the air arm under the stored orientation, a swap and a negation."""
    points, _, _ = sign_audit.probe_set(diagnostics)
    components = inputs.evaluate(points, inputs.filaments())
    as_built = measure.project(components, diagnostics)
    swapped = measure.project(components[:, ::-1], diagnostics)
    return {
        "stored": sign_audit.score_arm(measured, as_built),
        "components_swapped": sign_audit.score_arm(measured, swapped),
        "negated": sign_audit.score_arm(measured, -as_built),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    record = json.loads(args.groups.read_text())
    diagnostics = inputs.diagnostics()
    points, _, measured = sign_audit.probe_set(diagnostics)
    if not np.allclose(measured, record["vectors"]["measured"], rtol=0, atol=1e-12):
        raise SystemExit("the receipt's measured vector is not this diagnostics'")

    tables = dict(
        source=str(args.groups.resolve()),
        groups=group_table(record),
        projection=projection_arms(measured, diagnostics),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tables, indent=2) + "\n")
    print("GROUPS " + json.dumps(tables["groups"], indent=2), flush=True)
    print("PROJECTION " + json.dumps(tables["projection"]), flush=True)


if __name__ == "__main__":
    main()
