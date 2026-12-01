"""The packed section kernel charges each pair the axis rule that pair earns.

The cold build's dominant phase is the plasma grid's coupling solve, where the
array path walks its pairs in blocks of 128 and holds one axis rule per block.
Charging a whole block the graded rule because one of its pairs is near makes
the answer depend on how the pair list happens to be ordered, and makes a far
pair return something other than what it returns on its own. These tests pin
the property the list is partitioned for: what a pair is charged follows that
pair, not its neighbours.
"""

import numpy as np

from nova.biot.polygon import pad_batch
from nova.biot.polygonanalytic import _section_centroid, packed_analytic_moments


def _hexagon(centre_r, centre_z, radius=0.12):
    """Return a six-sided section centred at ``(centre_r, centre_z)``."""
    angle = np.pi / 6.0 + np.arange(6) * np.pi / 3.0
    return np.column_stack(
        (
            centre_r + radius * np.cos(angle),
            centre_z + radius * np.sin(angle),
        )
    )


def _rows(target_r, target_z, sections, expansion_centre):
    """Return the nine moment rows of one pair list through the numpy branch."""
    edge, weight, norm = pad_batch(sections)
    section_centre = np.asarray([_section_centroid(vertices) for vertices in sections])
    edge_count = edge.shape[0]
    return np.stack(
        packed_analytic_moments(
            np,
            np.asarray(target_r),
            np.asarray(target_z),
            np.asarray(edge),
            np.asarray(weight),
            np.asarray(norm),
            np.asarray(section_centre.T),
            np.asarray(
                np.broadcast_to(expansion_centre[:, None], section_centre.T.shape)
            ),
            np.asarray(np.full(len(sections), np.nan)),
            np.asarray(
                np.broadcast_to(
                    np.arange(edge_count, dtype=np.intp)[:, None],
                    (edge_count, len(sections)),
                )
            ),
        )
    )


def _mixed_case(count=240):
    """Return a pair list with one near pair in every seventeen.

    A near pair sits a few millimetres from its section's centre, where the
    kernel's own criterion admits it to the graded rule; every other pair is
    metres away, where the 12x12 rule applies.
    """
    sections = [
        _hexagon(1.0 + 0.02 * index, 0.3 * np.sin(index * 0.1))
        for index in range(count)
    ]
    near = np.zeros(count, dtype=bool)
    near[::17] = True
    target_r = np.asarray([1.0 + 0.02 * index for index in range(count)]) + 2.5
    target_z = np.full(count, 0.3)
    for index in np.flatnonzero(near):
        target_r[index] = sections[index][:, 0].mean() + 0.004
        target_z[index] = sections[index][:, 1].mean() + 0.003
    return sections, target_r, target_z


def test_a_pair_list_returns_the_same_rows_in_any_order():
    """Reordering the list moves no pair's rows, near ones included."""
    sections, target_r, target_z = _mixed_case()
    expansion_centre = _section_centroid(sections[0])

    rows = _rows(target_r, target_z, sections, expansion_centre)
    order = np.random.default_rng(0).permutation(len(sections))
    shuffled = _rows(
        target_r[order],
        target_z[order],
        [sections[index] for index in order],
        expansion_centre,
    )
    restored = np.empty_like(shuffled)
    restored[:, order] = shuffled
    np.testing.assert_array_equal(restored, rows)


def test_the_list_agrees_with_each_pair_evaluated_alone():
    """Every pair returns what it returns with no neighbour in its list, so the
    sum a block assembles is the sum of the pairs it holds.

    Agreement is to round-off and not bitwise, because a one-pair call and a
    240-pair call are differently shaped programs: measured over this case the
    two differ by at most 6.8e-20 absolute and 3.2e-14 relative.
    """
    sections, target_r, target_z = _mixed_case()
    expansion_centre = _section_centroid(sections[0])

    rows = _rows(target_r, target_z, sections, expansion_centre)
    alone = np.stack(
        [
            _rows(
                np.atleast_1d(target_r[index]),
                np.atleast_1d(target_z[index]),
                [sections[index]],
                expansion_centre,
            )[:, 0]
            for index in range(len(sections))
        ]
    ).T
    np.testing.assert_allclose(rows, alone, rtol=1.0e-13, atol=0.0)
