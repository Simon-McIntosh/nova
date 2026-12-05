"""Route-agreement verdicts for the WEST affine solve.

A route is admitted only when it reproduces the existing LU route's interaction
coefficients and probe fields within the ruling's bars: ``1e-11`` relative on
the coefficients and ``1e-12`` relative on the probe fields. Both measures are
relative to the reference route, and the coefficients carry a Frobenius figure
and a worst single-entry figure, so a single bad entry cannot hide inside a
small norm.
"""

from __future__ import annotations

import numpy as np

COEFFICIENT_BAR = 1e-11
PROBE_BAR = 1e-12


def coefficient_agreement(reference, candidate):
    """Relative Frobenius and worst-entry distance between two coefficient sets."""
    expected = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(candidate, dtype=np.float64)
    if expected.shape != actual.shape:
        raise ValueError("the two routes returned different coefficient shapes")
    difference = actual - expected
    scale = max(float(np.abs(expected).max()), 1e-300)
    return dict(
        frobenius_relative=float(
            np.linalg.norm(difference) / max(np.linalg.norm(expected), 1e-300)
        ),
        maximum_entry_relative=float(np.abs(difference).max() / scale),
    )


def probe_agreement(reference, candidate):
    """Per-probe relative field difference between two routes."""
    expected = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(candidate, dtype=np.float64)
    if expected.shape != actual.shape:
        raise ValueError("the two routes returned different probe-field shapes")
    norm = np.linalg.norm(expected, axis=1)
    if np.any(norm == 0):
        raise ValueError("a reference probe field is zero, so no relative bar exists")
    return (np.linalg.norm(actual - expected, axis=1) / norm).tolist()


def verdict(reference, candidate):
    """The agreement record and its pass flags at the ruling's bars."""
    coefficient = coefficient_agreement(
        reference["coefficients"], candidate["coefficients"]
    )
    probes = probe_agreement(reference["fields"], candidate["fields"])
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
