"""A displaced stored saddle must cross the declared saddle limit when scored.

The default lane skips this file.  A negative-control run points
``NOVA_MAST_BANK_PATH`` at a bank produced by
:mod:`scripts.mast_topology_bank.negative_control`, and the same file is run
twice: once at the unmutated bank, where the control row sits inside the
0.04 m limit, and once at the displaced bank, where it must not.  The failing
test id in the second arm is therefore one the first arm passes.

The gate-level flip is a different measurement and lives with the synthetic
fixed cohort in ``tests/test_demonstration_threshold_score.py``.  On the real
cohort the gate already fails for a DIII-D row, so a MAST displacement cannot
flip its verdict and a control claiming to do so would prove nothing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from benchmarks.demonstration_threshold_score import (
    SADDLE_DISTANCE_MAXIMUM_M,
    score_payloads,
)

MAST_BANK = os.environ.get("NOVA_MAST_BANK_PATH")
DIIID_BANK = os.environ.get(
    "NOVA_DIIID_BANK_PATH",
    "docs/figures/diiid-forward-onboarding/forward-gs-2026-11/forward_gs_receipt.json",
)
CONTROL_ROW = int(os.environ.get("NOVA_MAST_BANK_CONTROL_ROW", "0"))

pytestmark = pytest.mark.skipif(
    MAST_BANK is None, reason="negative control runs with NOVA_MAST_BANK_PATH set"
)


def _scored_control_row() -> tuple[dict, dict]:
    assert MAST_BANK is not None
    mast = json.loads(Path(MAST_BANK).read_text())
    diiid = json.loads(Path(DIIID_BANK).read_text())
    return mast, score_payloads(mast, diiid)


def test_control_row_saddle_is_inside_the_declared_limit() -> None:
    """Passes at the unmutated bank and must fail at the displaced one."""

    _mast, result = _scored_control_row()
    row = result["mast"]["rows"][CONTROL_ROW]

    assert row["saddle_distance_m"] is not None
    assert row["saddle_distance_m"] <= SADDLE_DISTANCE_MAXIMUM_M


def test_control_row_is_scored_from_its_stored_geometry() -> None:
    """The scorer's saddle for the control row is its stored point's distance."""

    mast, result = _scored_control_row()
    stored = mast["rows"][CONTROL_ROW]
    saddle = np.asarray(stored["nova_selected_saddle_m"], dtype=float)
    x_points = np.asarray(stored["efit_x_points_m"], dtype=float)
    x_points = x_points[np.isfinite(x_points).all(axis=1)]
    expected = float(np.min(np.linalg.norm(x_points - saddle, axis=1)))

    assert result["mast"]["rows"][CONTROL_ROW]["saddle_distance_m"] == pytest.approx(
        expected, rel=1e-12, abs=1e-12
    )
