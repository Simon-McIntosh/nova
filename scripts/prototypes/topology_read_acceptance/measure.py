"""Measure the topology read's analytic acceptance at the certificate rungs.

Every clause is computed from the read's own output and the analytic oracle:
position error in pitches, the per-cell area-fraction error normalised to the
median cell area, and the design budget C*(h/a)^p for that case.  The saddle
neighbourhood is the set the read itself marks as normal-form cells, so the two
budget classes are separated from the read's own accounting rather than from a
distance guess.  Rows are appended to a JSON file so a run can be split across
wall-clock chunks without losing the rungs that finished.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402
import numpy as np  # noqa: E402

from nova.equilibrium import topology  # noqa: E402
from nova.equilibrium.solve_request import TopologyPolicy  # noqa: E402
from tests.equilibrium import test_topology_read as fixture  # noqa: E402

COEFFICIENT = {"limited": 0.274714, "diverted": 2.1805365680219544}
LENGTH_SCALE = {"limited": 6.2, "diverted": 1.7}
CALIBRATED_RADIUS = 0.054806712567833996
PITCH_FLOOR = 1.5


def measure(kind: str, cells: int) -> dict:
    oracle, field, wall, axis, saddle = fixture._analytic_inputs(kind)
    geometry = fixture._realised_hex_geometry(wall, cells)
    pitch = float(np.median(np.asarray(geometry.pitch)))
    policy = TopologyPolicy(
        normal_form_radius=CALIBRATED_RADIUS if saddle is not None else 0.0,
        normal_form_pitch_floor=PITCH_FLOOR,
    )
    convention = topology.TopologyConvention.from_cocos(17, 1.0)
    result = jax.jit(topology.read)(field, geometry, convention, policy)
    jax.block_until_ready(result)

    reference, uncertainty = fixture._reference_cell_fractions(kind, oracle, geometry)
    area = np.asarray(geometry.full_area)
    membership = np.asarray(result.membership)
    error = np.abs(membership - reference) * area / np.median(area)
    near = np.asarray(result.normal_form_cells)
    budget = COEFFICIENT[kind] * (pitch / LENGTH_SCALE[kind]) ** 2

    x_points = np.asarray(result.x_points)[np.asarray(result.x_point_valid)]
    axis_error = float(np.linalg.norm(np.asarray(result.axis) - axis))
    saddle_error = (
        float(np.linalg.norm(x_points[0] - saddle)) if saddle is not None else None
    )
    row = {
        "case": kind,
        "cells": int(len(geometry.centre)),
        "pitch": pitch,
        "budget": budget,
        "valid": bool(result.valid),
        "qualified": bool(result.qualified),
        "reason": int(result.reason),
        "boundary_class": int(result.boundary_class),
        "axis_error_pitches": axis_error / pitch,
        "saddle_count": int(len(x_points)),
        "saddle_error_pitches": None if saddle_error is None else saddle_error / pitch,
        "smooth_max_error": float(np.max(error[~near])),
        "saddle_max_error": float(np.max(error[near])) if near.any() else 0.0,
        "normal_form_cells": int(np.count_nonzero(near)),
        "quadrature_uncertainty": float(np.max(uncertainty)),
        "membership_min": float(np.min(membership)),
        "membership_max": float(np.max(membership)),
        "backend": jax.default_backend(),
    }
    print("ACCEPTANCE_ROW " + json.dumps(row), flush=True)
    assert row["valid"] and row["qualified"], row
    assert row["boundary_class"] == (1 if kind == "diverted" else 0), row
    assert row["axis_error_pitches"] <= 1.0, row
    assert row["saddle_count"] == (1 if kind == "diverted" else 0), row
    if kind == "diverted":
        assert row["saddle_error_pitches"] <= 1.0, row
    assert max(row["smooth_max_error"], row["saddle_max_error"]) <= row["budget"], row
    assert 0.0 <= row["membership_min"] and row["membership_max"] <= 1.0, row
    print("ACCEPTANCE_PASS " + json.dumps({"case": kind, "cells": cells}), flush=True)
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=tuple(COEFFICIENT))
    parser.add_argument("--rungs", default="550,2000,5000,10000")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    rungs = [int(value) for value in arguments.rungs.split(",")]
    path = Path(arguments.out)
    rows = json.loads(path.read_text()) if path.exists() else []
    for cells in rungs:
        rows.append(measure(arguments.kind, cells))
        path.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
