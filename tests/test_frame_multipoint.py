"""Multi-point constraints link rows across a frame's subframes.

A row can be linked by its own label or by the name of the subframe it belongs
to, and the second form has to reach every row the subframe covers while
carrying the per-subframe stagger factor. These tests pin that frame-level
behaviour: which rows a subframe name expands to, and what the reduction
indices then say about them.
"""

import numpy as np

from nova.frame.framelink import FrameLink


def _two_subframes():
    """Return a frame of two subframes, the second holding one row."""
    return FrameLink(
        {
            "frame": ["Coil0", "Coil0", "Coil1"],
            "x": [1.0, 2.0, 3.0],
            "z": [0.0, 0.0, 0.0],
            "link": [False, False, False],
        },
        index=["Coil0_0", "Coil0_1", "Coil1_0"],
        metadata={"Required": ["x", "z"], "Additional": []},
    )


def test_expand_index_covers_every_row_of_a_named_subframe():
    """A subframe name expands to every row it covers, in index order. The
    first named subframe leads the constraint, so the caller names one factor
    per remaining subframe and the returned list drops the leader's row."""
    frame = _two_subframes()
    subindex, subfactor = frame.multipoint.expand_index(["Coil0", "Coil1"], [0.5])

    assert subindex == ["Coil0_0", "Coil0_1", "Coil1_0"]
    np.testing.assert_array_equal(subfactor, [1.0, 0.5])


def test_linking_two_subframes_links_their_rows_to_one_leader():
    """Linking by subframe name links every covered row to the first named
    subframe's lead row, and the reduction reports one independent row."""
    frame = _two_subframes()
    frame.multipoint.link(["Coil0", "Coil1"], factor=0.5, expand=True)

    assert frame.link.to_list() == ["", "Coil0_0", "Coil0_0"]
    np.testing.assert_array_equal(frame.factor, [1.0, 1.0, 0.5])
    np.testing.assert_array_equal(frame.ref, [0, 0, 0])
    np.testing.assert_array_equal(frame.subref, [0, 0, 0])
