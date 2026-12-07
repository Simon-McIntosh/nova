"""Show the refinement verdict rejects a probe change the limit forbids.

A verdict that reports complete for a change beyond the one-percent limit
measures nothing, so the control feeds the verdict both a passing and a failing
candidate and asserts the status it returns for each. The values are fixed
inputs, not measurements: the control exists to prove the gate fires.
"""

from __future__ import annotations

import numpy as np

from scripts.west_iron_linear.measure import refinement_verdict

LIMIT = 0.01
reference = np.array([2.4379e-4, 1.63357e-4, 7.2741e-5])

passing = reference * (1.0 + np.array([0.004, -0.003, 0.002]))
failing = reference * (1.0 + np.array([0.004, -0.02, 0.002]))

passed = refinement_verdict(reference, passing)
failed = refinement_verdict(reference, failing)

print("passing candidate", passed)
print("failing candidate", failed)
assert passed["status"] == "complete", passed
assert failed["status"] == "blocked", failed
assert abs(failed["maximum_change"] - 0.02) < 1e-12, failed
assert passed["maximum_change"] < LIMIT, passed
print("EXIT=0")
