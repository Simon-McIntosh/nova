"""Show the refinement producer refuses a probe change the limit forbids.

A verdict that reports complete for a change beyond the one-percent limit
measures nothing, so the control feeds the owner's verdict both a passing and a
failing pair and asserts the status it returns for each. It then feeds the
producer the same pairs, because the producer is what writes the receipt, and it
replaces the verdict itself, so a producer that recomputed the rule inline
instead of calling the owner would keep reporting complete and the control would
fail. The values are fixed inputs, not measurements: the control exists to prove
the gate fires.
"""

from __future__ import annotations

import numpy as np

from scripts.west_iron_linear import refinement_change
from scripts.west_iron_linear.measure import refinement_verdict

LIMIT = 0.01
REFERENCE = np.array([2.4379e-4, 1.63357e-4, 7.2741e-5])
PROBES = [[5.52, 0.0], [6.52, 0.0], [8.52, 0.0]]
PASSING = [0.004, -0.003, 0.002]
FAILING = [0.004, -0.02, 0.001]


def receipts(change):
    reference = REFERENCE
    candidate = reference * (1.0 + np.asarray(change, dtype=float))
    return (
        {
            "mesh": "graded-16-80",
            "probes_m": PROBES,
            "combined": {"magnitude_T": reference.tolist()},
        },
        {
            "mesh": "graded-8-40",
            "probes_m": PROBES,
            "full_drive": {
                "magnitude_T": candidate.tolist(),
                "converged": True,
                "iterations": 8,
            },
        },
    )


passed = refinement_verdict(REFERENCE, REFERENCE * (1.0 + np.asarray(PASSING)))
failed = refinement_verdict(REFERENCE, REFERENCE * (1.0 + np.asarray(FAILING)))
print("owner passing candidate", passed)
print("owner failing candidate", failed)
assert passed["status"] == "complete", passed
assert failed["status"] == "blocked", failed
assert abs(failed["maximum_change"] - 0.02) < 1e-12, failed
assert passed["maximum_change"] < LIMIT, passed

passed_row = refinement_change.refinement_row(*receipts(PASSING))
failed_row = refinement_change.refinement_row(*receipts(FAILING))
print("producer passing candidate", passed_row["status"], passed_row["maximum_change"])
print("producer failing candidate", failed_row["status"], failed_row["maximum_change"])
assert passed_row["status"] == "complete", passed_row
assert failed_row["status"] == "blocked", failed_row
assert abs(failed_row["maximum_change"] - 0.02) < 1e-12, failed_row

original = refinement_change.refinement_verdict


def forced(reference, candidate):
    return {
        "status": "blocked",
        "relative_change": [0.0, 0.0, 0.0],
        "maximum_change": 0.0,
    }


refinement_change.refinement_verdict = forced
try:
    forced_row = refinement_change.refinement_row(*receipts([0.001, 0.001, 0.001]))
finally:
    refinement_change.refinement_verdict = original
print("producer under a replaced verdict", forced_row["status"])
assert forced_row["status"] == "blocked", forced_row
print("EXIT=0")
