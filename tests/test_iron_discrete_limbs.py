"""Regression cover for the discrete-limb measurement.

The six limbs are straight bars of uniform bricks, sampled from the limb cells'
magnetisation and imaged by rotation alone. Three properties carry the
measurement, and each fails loudly if a change alters the iron the sector
represents: the sector spans both halves of the midplane over the limb's
section, the sampled bricks reproduce the cell-integrated dipole of an
up-down asymmetric magnetisation, and the imaging keeps a half-odd moment that
an up-down mirror would erase.
"""

import numpy as np
import pytest

from scripts.iron_discrete_limbs import measure, representations
from scripts.prototypes.iron_limb_fill import bricks

BOUNDS = (4.7965, -2.4003, 5.9965, 2.4003)
WIDTH = 0.8
SIZE = 0.10
SECTION = (BOUNDS[2] - BOUNDS[0]) * (BOUNDS[3] - BOUNDS[1])


def cell_dipole(boxes):
    """Return the axial dipole of the iron in ``boxes`` over all six limbs."""
    return (
        6
        * WIDTH
        * sum((x1 - x0) * (y1 - y0) * vertical for x0, x1, y0, y1, _, vertical in boxes)
    )


def test_the_sector_spans_both_halves_of_the_limb_section():
    centres, half = measure.sector_bricks(BOUNDS, WIDTH, SIZE)
    assert centres[:, 2].min() < 0.0 < centres[:, 2].max()
    assert np.allclose(half, SIZE / 2)
    volume = bricks.SECTORS * len(centres) * SIZE**3
    assert volume == pytest.approx(bricks.SECTORS * WIDTH * SECTION, rel=1e-3)
    radius = np.hypot(centres[:, 0], centres[:, 1]).min()
    assert radius < BOUNDS[0] + SIZE


def test_the_sampled_bricks_carry_the_cell_dipole():
    boxes = [
        (BOUNDS[0], BOUNDS[2], 0.0, BOUNDS[3], 0.0, -1.5e5),
        (BOUNDS[0], BOUNDS[2], BOUNDS[1], 0.0, 0.0, -1.1e5),
    ]
    centres, half = measure.sector_bricks(BOUNDS, WIDTH, SIZE)
    moment = measure.sample_bricks(centres, half, boxes)
    sector = bricks.SECTORS * SIZE**3 * moment.sum(axis=0)
    assert sector[2] == pytest.approx(cell_dipole(boxes), rel=1e-2)


def test_an_up_down_asymmetric_moment_survives_the_sampling():
    boxes = [
        (BOUNDS[0], BOUNDS[2], 0.0, BOUNDS[3], 3.0e2, -1.5e5),
        (BOUNDS[0], BOUNDS[2], BOUNDS[1], 0.0, -3.0e2, -1.1e5),
    ]
    centres, half = measure.sector_bricks(BOUNDS, WIDTH, SIZE)
    moment = measure.sample_bricks(centres, half, boxes)
    assert moment[:, 2].min() < 0.0
    assert np.ptp(moment[:, 2]) > 1e4


def test_rotation_only_imaging_keeps_a_half_odd_field():
    centres = np.array([[5.4, 0.0, 0.3]])
    half = np.full(3, 0.05)
    axis = np.array([[0.0, 0.0, 1.0]])
    targets = np.array([[6.0, 0.0, 0.0]])
    shared = dict(centres=centres, half=half)
    mirrored = bricks.response(targets, **shared, mirror=True) @ axis.reshape(-1)
    rotated = bricks.response(targets, **shared, mirror=False) @ axis.reshape(-1)
    assert abs(rotated[0]) > 1e-6
    assert abs(mirrored[0]) < 1e-3 * abs(rotated[0])


def test_cell_values_drops_the_gradients_without_touching_the_input():
    coefficients = np.array([[[1.0, 2.0, 3.0], [-4.0, -5.0, -6.0]]], dtype=float)
    reduced = representations.cell_values(coefficients)
    assert np.array_equal(reduced[:, :, 0], coefficients[:, :, 0])
    assert not reduced[:, :, 1:].any()
    # A float64 input needs no conversion, so the assertion below pins the
    # copy rather than the dtype: a reduction that zeroed the gradients in
    # place would still pass the value comparison above and fail here.
    assert not np.shares_memory(reduced, coefficients)
    assert np.array_equal(coefficients[0, 0], [1.0, 2.0, 3.0])


def test_the_figure_reuses_the_shared_label_check():
    from scripts.iron_discrete_limbs import figure as figure_module
    from scripts.prototypes.certificate_rows_remeasure import certificate_panel

    assert figure_module.check_labels is certificate_panel.check_labels


def test_the_label_check_refuses_a_legend_drawn_over_the_axes():
    from scripts.iron_discrete_limbs import figure as figure_module

    import matplotlib.pyplot as plt

    drawn, axis = plt.subplots()
    axis.plot([0.0, 1.0], [0.0, 1.0], label="series")
    axis.legend(loc="center")
    try:
        with pytest.raises(ValueError, match="sits on the panel data"):
            figure_module.check_labels(drawn)
    finally:
        plt.close(drawn)


def test_the_label_check_accepts_a_legend_above_the_axes():
    from scripts.iron_discrete_limbs import figure as figure_module

    import matplotlib
    import matplotlib.pyplot as plt

    drawn, axis = plt.subplots()
    axis.plot([0.0, 1.0], [0.0, 1.0], label="series")
    # Explicit limits and pruned locators, as the figure sets them: a locator
    # left on the autoscaled range keeps label objects for ticks just outside
    # the view, and the check measures those as text that leaves the canvas.
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, prune="both"))
    axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, prune="both"))
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    drawn.tight_layout(rect=(0.0, 0.0, 1.0, 0.9))
    try:
        assert figure_module.check_labels(drawn) > 0
    finally:
        plt.close(drawn)
