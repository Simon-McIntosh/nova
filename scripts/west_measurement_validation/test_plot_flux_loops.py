"""Terms are drawn as separate bars and the marks carry their sum."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.west_measurement_validation.plot_flux_loops import (
    TERMS,
    predicted_flux,
    term_offsets,
)

RECEIPT = Path(__file__).with_name("west_flux_loops_receipt.json")


def terms_for(rows):
    return {
        column: definition for column, definition in TERMS.items() if column in rows[0]
    }


@pytest.mark.parametrize("count", [2, 3])
def test_every_term_gets_its_own_row_offset(count):
    offsets = term_offsets(count)
    assert len(offsets) == count
    assert len(set(offsets)) == count
    # No offset reaches the next loop's band, so terms of one loop never
    # collide with another loop's terms.
    assert max(abs(offset) for offset in offsets) < 0.5


def test_prediction_is_the_sum_of_the_drawn_terms():
    # flat-top loop 001: positive coil and iron, negative plasma
    rows = [
        {
            "coil_Wb": 1.5654921558031525,
            "iron_Wb": 1.0931182132998776,
            "plasma_Wb": -2.134084401714104,
        }
    ]
    predicted = predicted_flux(rows, terms_for(rows))
    assert predicted[0] == pytest.approx(0.5245259673889264, abs=1e-9)
    # The per-sign sums a stacked drawing would have shown are not the sum.
    assert predicted[0] != pytest.approx(2.6586103691030301, abs=1e-6)


def test_receipt_prediction_is_the_sum_of_its_terms():
    record = json.loads(RECEIPT.read_text())
    for key in ("vacuum", "flat_top"):
        rows = record["slices"][key]["loops"]
        predicted = predicted_flux(rows, terms_for(rows))
        recorded = np.array([float(row["predicted_Wb"]) for row in rows])
        assert np.allclose(predicted, recorded, rtol=0.0, atol=1e-9)
