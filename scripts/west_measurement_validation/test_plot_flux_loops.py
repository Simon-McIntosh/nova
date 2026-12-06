"""The term waterfall chains the signed terms to the predicted flux."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.west_measurement_validation.plot_flux_loops import TERMS, waterfall

RECEIPT = Path(__file__).with_name("west_flux_loops_receipt.json")


def terms_for(rows):
    return {
        column: definition for column, definition in TERMS.items() if column in rows[0]
    }


def test_mixed_sign_terms_form_one_contiguous_chain():
    # flat-top loop 001 as measured: positive coil and iron, negative plasma
    rows = [
        {
            "coil_Wb": 1.5654921558031525,
            "iron_Wb": 1.0931182132998776,
            "plasma_Wb": -2.134084401714104,
        }
    ]
    terms = terms_for(rows)
    edges = waterfall(rows, terms)

    assert edges[0, 0] == pytest.approx(0.0, abs=0.0)
    for index, column in enumerate(terms, start=1):
        assert edges[index, 0] - edges[index - 1, 0] == pytest.approx(
            float(rows[0][column]), abs=1e-12
        )
    # The chain ends at the prediction the receipt records, not at either
    # per-sign sum: a split by sign stops at +2.6586 and -2.1341.
    assert edges[-1, 0] == pytest.approx(0.5245259673889264, abs=1e-9)
    assert edges[-1, 0] != pytest.approx(2.6586103691030301, abs=1e-6)


def test_receipt_waterfall_ends_at_the_recorded_prediction():
    record = json.loads(RECEIPT.read_text())
    for key in ("vacuum", "flat_top"):
        rows = record["slices"][key]["loops"]
        terms = terms_for(rows)
        edges = waterfall(rows, terms)
        recorded = np.array([float(row["predicted_Wb"]) for row in rows])
        assert np.allclose(edges[-1], recorded, rtol=0.0, atol=1e-9)
        assert np.all(edges[0] == 0.0)
        # Every loop's chain is contiguous: each segment starts where the
        # previous one ended, so no loop is drawn as two disconnected bars.
        for index, column in enumerate(terms, start=1):
            step = edges[index] - edges[index - 1]
            assert np.allclose(
                step, [float(row[column]) for row in rows], rtol=0.0, atol=1e-12
            )
