"""Route-agreement verdicts for the WEST affine solve.

A route is admitted only when it reproduces the existing LU route's interaction
coefficients and probe fields within the ruling's bars: ``1e-11`` relative on
the coefficients and ``1e-12`` relative on the probe fields. Both measures are
relative to the reference route, and the coefficients carry a Frobenius figure
and a worst single-entry figure, so a single bad entry cannot hide inside a
small norm.

The two measures are the owner's, in :mod:`scripts.west_iron_linear.measure`,
asked for their values without a bound so the verdict can report a failing
route rather than refusing it at the first one.
"""

from __future__ import annotations

import numpy as np

from scripts.west_iron_linear.measure import (
    coefficient_agreement as _coefficient_distance,
    probe_agreement as _probe_distance,
)

COEFFICIENT_BAR = 1e-11
PROBE_BAR = 1e-12


def verdict(reference, candidate):
    """The agreement record and its pass flags at the ruling's bars."""
    coefficient = _coefficient_distance(
        reference["coefficients"], candidate["coefficients"], bar=None
    )
    probes = _probe_distance(reference["fields"], candidate["fields"], bar=None)
    worst = max(
        coefficient["frobenius_relative"], coefficient["maximum_entry_relative"]
    )
    return dict(
        coefficient=coefficient,
        coefficient_worst=worst,
        probe_relative=probes,
        coefficient_pass=bool(worst <= COEFFICIENT_BAR),
        probe_pass=bool(float(np.max(probes)) <= PROBE_BAR),
    )
