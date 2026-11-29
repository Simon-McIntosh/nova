"""A displaced stored saddle must fail the demonstration saddle gate.

The default lane skips this file.  A negative-control run points
``NOVA_MAST_BANK_PATH`` at a bank produced by
:mod:`scripts.mast_topology_bank.negative_control` and requires the scorer to
reject it, so an intact gate cannot accept a bank it should refuse.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from benchmarks.demonstration_threshold_score import score_payloads

MAST_BANK = os.environ.get("NOVA_MAST_BANK_PATH")
DIIID_BANK = os.environ.get(
    "NOVA_DIIID_BANK_PATH",
    "docs/figures/diiid-forward-onboarding/forward-gs-2026-11/forward_gs_receipt.json",
)

pytestmark = pytest.mark.skipif(
    MAST_BANK is None, reason="negative control runs with NOVA_MAST_BANK_PATH set"
)


def test_scored_bank_satisfies_the_declared_row_saddle_gate() -> None:
    assert MAST_BANK is not None
    mast = json.loads(Path(MAST_BANK).read_text())
    diiid = json.loads(Path(DIIID_BANK).read_text())

    result = score_payloads(mast, diiid)

    assert result["gates"]["declared_row_saddle_distance"]["passes"]
