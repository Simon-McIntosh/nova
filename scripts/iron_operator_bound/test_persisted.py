"""Assertions that fail if the operator bound's cell weighting regresses.

The localisation reads a witness's energy from ``Q G``, the operator weighted
by the cell metric.  ``numerator_matrix`` must weight the operator's rows by
each cell's six-by-six block, gathered through the cell-major position;
weighting the columns instead reads ``G Q`` and moves the energy onto other
cells.  Each assertion compares the module against a reference computed below.

    pytest scripts/iron_operator_bound/test_persisted.py
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from scripts.iron_operator_bound.persisted import (
    layout,
    localise,
    numerator_matrix,
    to_cells,
    to_components,
)

CELLS = 4
ENTRIES = 6
COMPONENTS = 2
BASIS = 3
PLANE = 0.5


def entries_of(vector, count):
    """Return a component-major vector as (cell, 6), derived here.

    The state stores component, then cell, then basis, so entry (cell, 3 *
    component + basis) sits at 3 * component * count + 3 * cell + basis.  The
    reference reads that layout directly rather than through the module's
    position, so it does not move with the code it checks.
    """
    cells = np.empty((count, ENTRIES))
    for component in range(COMPONENTS):
        for cell in range(count):
            start = BASIS * component * count + BASIS * cell
            cells[cell, BASIS * component : BASIS * (component + 1)] = vector[
                start : start + BASIS
            ]
    return cells


def place_of(cell, count):
    """Return the component-major entries of one cell, in (component, basis) order."""
    return np.asarray(
        [
            BASIS * component * count + BASIS * cell + basis
            for component in range(COMPONENTS)
            for basis in range(BASIS)
        ]
    )


def components_of(cells, count):
    """Return a (cell, 6) array as a component-major vector, by the reference."""
    vector = np.empty(ENTRIES * count)
    for cell in range(count):
        vector[place_of(cell, count)] = cells[cell]
    return vector


def cellwise(count, blocks, vector):
    """Apply per-cell blocks to a component-major vector, by a local reference."""
    cells = entries_of(vector, count)
    acted = np.asarray([blocks[cell] @ cells[cell] for cell in range(count)])
    return components_of(acted, count)


def synthetic(*, block_diagonal=False, seed=11):
    """Return a small dense source in the shape the instrument reads."""
    generator = np.random.default_rng(seed)
    dimension = ENTRIES * CELLS
    metric = np.empty((CELLS, ENTRIES, ENTRIES))
    for cell in range(CELLS):
        draw = generator.normal(size=(ENTRIES, ENTRIES))
        metric[cell] = draw @ draw.T + 6.0 * np.eye(ENTRIES)
    if block_diagonal:
        matrix = np.zeros((dimension, dimension))
        for cell in range(CELLS):
            draw = np.random.default_rng(seed + cell).normal(size=(ENTRIES, ENTRIES))
            place = place_of(cell, CELLS)
            matrix[np.ix_(place, place)] = draw @ draw.T + np.eye(ENTRIES)
    else:
        draw = generator.normal(size=(dimension, dimension))
        matrix = (draw + draw.T) / 2 + 10.0 * np.eye(dimension)
    polygons = [
        np.asarray(
            [
                [float(cell), -PLANE],
                [cell + PLANE, -PLANE],
                [cell + PLANE, PLANE],
                [float(cell), PLANE],
            ]
        )
        for cell in range(CELLS)
    ]
    cells = SimpleNamespace(
        polygons=polygons,
        centroids=np.asarray([[cell + PLANE / 2, 0.0] for cell in range(CELLS)]),
        areas=np.full(CELLS, 2 * PLANE * PLANE),
    )
    return dict(
        operator=matrix,
        metric_blocks=metric,
        position=layout(CELLS),
        cells=cells,
        count=CELLS,
        dimension=dimension,
        action=lambda vector: matrix @ vector,
        metric_action=lambda vector: cellwise(CELLS, metric, vector),
    )


def cell_energy(data, witness, cell):
    """Return x_c.T Q_c G x_c for one cell, by the reference above."""
    weighted = entries_of(cellwise(CELLS, data["metric_blocks"], witness), CELLS)
    acting = entries_of(data["action"](witness), CELLS)
    return float(weighted[cell] @ acting[cell])


def test_numerator_matrix_weights_the_operator_rows_by_their_cell_metric():
    data = synthetic()
    acted = numerator_matrix(data, chunk=2)
    expected = np.array(data["operator"])
    for cell in range(CELLS):
        rows = data["position"][ENTRIES * cell : ENTRIES * (cell + 1)]
        expected[rows] = data["metric_blocks"][cell] @ data["operator"][rows]
    assert np.allclose(acted, expected, rtol=1e-13, atol=1e-12)


def test_numerator_matrix_does_not_weight_the_operator_columns():
    data = synthetic()
    acted = numerator_matrix(data)
    columns = np.array(data["operator"])
    for cell in range(CELLS):
        selected = data["position"][ENTRIES * cell : ENTRIES * (cell + 1)]
        columns[:, selected] = columns[:, selected] @ data["metric_blocks"][cell]
    assert np.abs(acted - columns).max() > 1.0e-3


def test_numerator_matrix_does_not_depend_on_the_chunk_size():
    data = synthetic()
    assert np.array_equal(
        numerator_matrix(data, chunk=CELLS), numerator_matrix(data, chunk=1)
    )


def test_the_cell_major_position_round_trips_a_component_major_vector():
    position = layout(CELLS)
    assert list(position[:ENTRIES]) == [
        0,
        1,
        2,
        3 * CELLS,
        3 * CELLS + 1,
        3 * CELLS + 2,
    ]
    vector = np.arange(ENTRIES * CELLS, dtype=np.float64)
    assert np.array_equal(to_components(to_cells(vector, position), position), vector)


def test_localise_shares_sum_to_one_when_no_energy_crosses_between_cells():
    data = synthetic(block_diagonal=True)
    witness = np.random.default_rng(3).normal(size=data["dimension"])
    split = localise(data, witness)
    shares = {entry["cell"]: entry["share"] for entry in split["cells"]}
    expected = {cell: cell_energy(data, witness, cell) for cell in range(CELLS)}
    total = sum(expected.values())
    for cell in range(CELLS):
        assert np.isclose(shares[cell], expected[cell] / total, rtol=1e-11, atol=1e-13)
    assert np.isclose(sum(shares.values()), 1.0, atol=1e-12)
    assert max(shares, key=shares.get) == max(expected, key=expected.get)


def test_localise_reports_cross_cell_energy_as_a_pair_rather_than_as_a_cell():
    data = synthetic()
    witness = np.random.default_rng(5).normal(size=data["dimension"])
    split = localise(data, witness)
    shares = {entry["cell"]: entry["share"] for entry in split["cells"]}
    assert abs(sum(shares.values()) - 1.0) > 1.0e-3
    assert split["pairs"]


def test_the_monitored_solve_recovers_the_gate_shell_spectrum():
    """The monitored Lanczos must reproduce the owner's dense top eigenvalue.

    The gate shell has a dense spectrum clustered just under the bound, which
    is where a restarted 48-vector basis stopped resolving the top pair. The
    monitored solve keeps several hundred directions; where the owner can solve
    the same operator densely, the two readings have to agree.
    """
    from scripts.iron_operator_bound.block_quotient import gate_check

    row = gate_check()
    assert row["passes"], row
