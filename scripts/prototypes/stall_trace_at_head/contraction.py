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
