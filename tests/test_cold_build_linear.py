"""The packed section kernel charges each pair the axis rule that pair earns.

The cold build's dominant phase is the plasma grid's coupling solve, where the
array path walks its pairs in blocks of 128 and holds one axis rule per block.
Charging a whole block the graded rule because one of its pairs is near makes
the answer depend on how the pair list happens to be ordered, and makes a far
pair return something other than what it returns on its own. The array path
sorts the near pairs ahead of the far ones before chunking, so the property
holds exactly while the class boundary falls on a block edge; a list whose near
count is not a multiple of the block width leaves one block straddling the
boundary, and its far members pay the graded rule at round-off. These tests
configure double precision and drive the array branch, which is where that
partition is; the reference loop on the CPU branch already picks the rule per
pair and cannot show the property failing.
"""

import jax
import numpy as np
from jax import numpy as jnp

from nova.biot.polygon import pad_batch
from nova.biot.polygonanalytic import _section_centroid, packed_analytic_moments
from nova.jax.config import configure_dtypes

BLOCK = 128


def _configure():
    """Establish double precision before any array is built."""
    configure_dtypes()
    assert jax.config.jax_enable_x64 is True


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
    """Return the nine moment rows of one pair list through the array branch."""
    edge, weight, norm = pad_batch(sections)
    section_centre = np.asarray([_section_centroid(vertices) for vertices in sections])
    edge_count = edge.shape[0]
    rows = packed_analytic_moments(
        jnp,
        jnp.asarray(target_r, dtype=jnp.float64),
        jnp.asarray(target_z, dtype=jnp.float64),
        jnp.asarray(edge, dtype=jnp.float64),
        jnp.asarray(weight, dtype=jnp.float64),
        jnp.asarray(norm, dtype=jnp.float64),
        jnp.asarray(section_centre.T, dtype=jnp.float64),
        jnp.asarray(
            np.broadcast_to(expansion_centre[:, None], section_centre.T.shape),
            dtype=jnp.float64,
        ),
        jnp.asarray(np.full(len(sections), np.nan), dtype=jnp.float64),
        jnp.asarray(
            np.broadcast_to(
                np.arange(edge_count, dtype=np.int32)[:, None],
                (edge_count, len(sections)),
            ),
            dtype=jnp.int32,
        ),
    )
    return np.stack([np.asarray(row) for row in rows])


def _mixed_case(near_count=BLOCK, far_count=112):
    """Return a pair list whose near members fill exactly one block.

    A near pair sits a few millimetres from its section's centre, where the
    kernel's own criterion admits it to the graded rule; every other pair is
    metres away, where the 12x12 rule applies. The near pairs are scattered
    through the authored order, as a solve scatters them, and their count is a
    multiple of the block width so that the kernel's sort leaves no block
    straddling the two populations.
    """
    assert near_count % BLOCK == 0
    count = near_count + far_count
    sections = [
        _hexagon(1.0 + 0.02 * index, 0.3 * np.sin(index * np.pi / 6.0))
        for index in range(count)
    ]
    near = np.zeros(count, dtype=bool)
    near[np.linspace(0, count - 1, near_count).astype(np.intp)] = True
    assert np.count_nonzero(near) == near_count
    target_r = np.asarray([1.0 + 0.02 * index for index in range(count)]) + 2.5
    target_z = np.full(count, 0.3)
    for index in np.flatnonzero(near):
        target_r[index] = sections[index][:, 0].mean() + 0.004
        target_z[index] = sections[index][:, 1].mean() + 0.003
    return sections, target_r, target_z, near


def _without_near(target_r, target_z, sections, near):
    """Move every near target far from its section, keeping the far ones."""
    moved_r = np.array(target_r, dtype=np.float64, copy=True)
    moved_z = np.array(target_z, dtype=np.float64, copy=True)
    for index in np.flatnonzero(near):
        moved_r[index] = sections[index][:, 0].mean() + 5.0
        moved_z[index] = sections[index][:, 1].mean() + 5.0
    return moved_r, moved_z


def _far_probes(count=BLOCK):
    """Return far sections and targets, used to keep a lone pair in a block."""
    sections = [
        _hexagon(0.4 + 0.02 * index, 1.5 + 0.01 * index) for index in range(count)
    ]
    target_r = np.full(count, 6.0)
    target_z = np.zeros(count)
    return sections, target_r, target_z


def test_a_pair_list_returns_the_same_rows_in_any_order():
    """Reordering the list moves no pair's rows, near ones included.

    The list spans two blocks and its near members fill the first exactly, so
    the block a pair lands in is set by the pair's own rule and not by where
    the authored order put it.
    """
    _configure()
    sections, target_r, target_z, near = _mixed_case()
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


def test_a_far_pair_returns_the_same_rows_whatever_shares_its_list():
    """A far pair's rows are bitwise those of a list with no near pair in it.

    Both lists hold the same 240 sections in the same shape, so this compares
    one program with itself: only which rule the far pairs are charged can move
    the result, and the sort must leave them on the cheap one. A block that
    mixes the populations charges every member the graded rule, which moves far
    rows at round-off rather than bitwise.
    """
    _configure()
    sections, target_r, target_z, near = _mixed_case()
    expansion_centre = _section_centroid(sections[0])
    far_r, far_z = _without_near(target_r, target_z, sections, near)

    mixed = _rows(target_r, target_z, sections, expansion_centre)
    without = _rows(far_r, far_z, sections, expansion_centre)
    np.testing.assert_array_equal(mixed[:, ~near], without[:, ~near])


def test_a_pair_agrees_with_itself_evaluated_with_no_neighbour():
    """Every eighth pair returns what it returns with no neighbour in its list,
    so the sum a block assembles is the sum of the pairs it holds.

    Each is measured in a list of far probes, which keeps the call at the block
    width the list call uses. Agreement is to round-off and not bitwise,
    because a 129-pair call and a 240-pair call are differently shaped
    programs.
    """
    _configure()
    sections, target_r, target_z, _ = _mixed_case()
    expansion_centre = _section_centroid(sections[0])
    probe_sections, probe_r, probe_z = _far_probes()

    rows = _rows(target_r, target_z, sections, expansion_centre)
    measured = list(range(0, len(sections), 8))
    alone = np.stack(
        [
            _rows(
                np.concatenate((target_r[index : index + 1], probe_r)),
                np.concatenate((target_z[index : index + 1], probe_z)),
                [sections[index], *probe_sections],
                expansion_centre,
            )[:, 0]
            for index in measured
        ]
    ).T
    np.testing.assert_allclose(rows[:, measured], alone, rtol=1.0e-13, atol=0.0)
