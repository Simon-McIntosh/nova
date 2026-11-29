"""Tail contraction of a residual history."""

from __future__ import annotations

import math
from collections.abc import Sequence


def tail_contraction(values: Sequence[float], window: int) -> float | None:
    """Return the geometric mean of the last ``window`` consecutive ratios.

    ``values`` is a residual history in solve order.  Non-finite and
    non-positive entries are dropped first, so padding and a converged zero
    residual do not contribute a ratio.  ``None`` is returned when fewer than
    two usable values remain.
    """
    finite = [float(value) for value in values if math.isfinite(value) and value > 0.0]
    if len(finite) < 2:
        return None
    ratios = [
        math.log(finite[index + 1] / finite[index]) for index in range(len(finite) - 1)
    ]
    tail = ratios[-window:] if len(ratios) >= window else ratios
    return math.exp(sum(tail) / len(tail))


def projected_promotions(
    terminal: float, q: float | None, criterion: float = 1.0e-8
) -> float | None:
    """Return the promotions a series at ``terminal`` needs to reach ``criterion``.

    The projection is the exponential fit's own inversion, so it states what the
    measured rate implies rather than a solve's outcome: a series already at or
    below the criterion needs none, and a series that is not contracting (q at
    or above one) never reaches it.
    """
    terminal = float(terminal)
    if terminal <= criterion:
        return 0.0
    if q is None or not 0.0 < q < 1.0:
        return None
    return math.log(criterion / terminal) / math.log(q)
