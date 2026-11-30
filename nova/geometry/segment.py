"""Point-to-segment distance shared by the geometry and biot consumers."""

import numpy as np

__all__ = ["point_to_segment_distance"]


def point_to_segment_distance(points, starts, ends):
    """Return each point's distance to its segment, clipped to the segment ends.

    The arguments broadcast against each other, so callers pair one point with
    one segment in aligned (n,2) arrays or compare a point block against a
    segment block with (c,1,2) against (1,s,2).

    The projection fraction is clamped to [0, 1]: the unclamped foot of the
    perpendicular can fall outside the segment, and an unclamped foot reports
    zero distance for any two segments whose infinite lines meet, including
    collinear neighbours a cell apart along a limb and perpendicular
    neighbours meeting outside both spans.  Clamping keeps the four endpoint
    distances a bound on the segment-to-segment distance and leaves zero only
    where an endpoint genuinely lies on the other segment.
    """
    points = np.asarray(points, dtype=float)
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    span = ends - starts
    squared_length = np.einsum("...i,...i->...", span, span)
    fraction = np.einsum("...i,...i->...", points - starts, span) / np.where(
        squared_length > 0.0, squared_length, 1.0
    )
    fraction = np.clip(fraction, 0.0, 1.0)
    offset = points - (starts + fraction[..., None] * span)
    return np.sqrt(np.einsum("...i,...i->...", offset, offset))
