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
    block_matrix,
    layout,
    localise,
    numerator_matrix,
    symmetric_square_root,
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
    """Return a small dense source in the shape the instrument reads.

    The metric is the per-component repetition of a Gram block, which is what
    ``persisted.gram_metric`` builds and what the generalised-spectrum owner
    accepts, so the dense reference and the instrument are solved against the
    same metric.
    """
    generator = np.random.default_rng(seed)
    dimension = ENTRIES * CELLS
    metric = np.empty((CELLS, ENTRIES, ENTRIES))
    for cell in range(CELLS):
        draw = generator.normal(size=(BASIS, BASIS))
        block = draw @ draw.T + 6.0 * np.eye(BASIS)
        metric[cell] = np.zeros((ENTRIES, ENTRIES))
        metric[cell, :BASIS, :BASIS] = block
        metric[cell, BASIS:, BASIS:] = block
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


def test_the_monitored_solve_matches_the_dense_generalised_spectrum():
    """The monitored Lanczos must reproduce a dense generalised eigenvalue.

    The solve works on the symmetric reduction ``Q^{1/2} G Q^{-1/2}`` and
    reports the quotient of ``G`` in the cell metric, with the witness deflated
    back to the state's own scaling. A small dense operator and metric are
    solved both by the monitored Lanczos and by a dense eigensolver, and the
    two largest quotients and the returned residual must agree, so a metric or
    deflation error cannot pass as a converged solve.
    """
    from nova.biot import magnetisation as iron

    from scripts.iron_operator_bound.block_quotient import solve

    data = synthetic()
    matrix = np.asarray(data["operator"], dtype=np.float64)
    blocks = np.asarray(data["metric_blocks"], dtype=np.float64)
    dimension = data["dimension"]
    root_blocks = symmetric_square_root(blocks)
    inverse_blocks = np.linalg.inv(root_blocks)
    metric = block_matrix(blocks, CELLS)
    root = block_matrix(root_blocks, CELLS)
    inverse = block_matrix(inverse_blocks, CELLS)

    def symmetric_action(vector):
        left = root @ (matrix @ (inverse @ vector))
        right = inverse @ (matrix.T @ (root @ vector))
        return (left + right) / 2

    def state_action(vector):
        left = metric @ (matrix @ vector)
        right = matrix.T @ (metric @ vector)
        return (left + right) / 2

    reference = float(
        iron.galerkin_block_spectrum(blocks[:, :BASIS, :BASIS], matrix)["maximum"]
    )
    source = dict(
        dimension=dimension,
        symmetric_action=symmetric_action,
        state_action=state_action,
        metric_action=lambda vector: metric @ vector,
        deflate=lambda vector: inverse @ vector,
        action=lambda vector: matrix @ vector,
    )
    peak = solve(
        source,
        size=dimension,
        tolerance=1e-12,
        maxiter=dimension,
        every=4,
        cluster=2,
        label="synthetic",
    )
    assert abs(peak["maximum"] - reference) <= 1e-10 * abs(reference)
    assert peak["residual"] <= 1e-10


def certificate_source(quotient):
    """Return a synthetic source and its dense largest quotient.

    The random operator is rescaled so its largest quotient is ``quotient``,
    which lets a test place the operator on either side of the bound.
    """
    from nova.biot import magnetisation as iron

    data = synthetic()
    matrix = np.asarray(data["operator"], dtype=np.float64)
    blocks = np.asarray(data["metric_blocks"], dtype=np.float64)
    grams = blocks[:, :BASIS, :BASIS]
    dimension = data["dimension"]
    root_blocks = symmetric_square_root(blocks)
    inverse_blocks = np.linalg.inv(root_blocks)
    metric = block_matrix(blocks, CELLS)
    root = block_matrix(root_blocks, CELLS)
    inverse = block_matrix(inverse_blocks, CELLS)

    def symmetric_action(vector):
        left = root @ (matrix @ (inverse @ vector))
        right = inverse @ (matrix.T @ (root @ vector))
        return (left + right) / 2

    def state_action(vector):
        left = metric @ (matrix @ vector)
        right = matrix.T @ (metric @ vector)
        return (left + right) / 2

    matrix = matrix * (
        quotient / iron.galerkin_block_spectrum(grams, matrix)["maximum"]
    )
    reference = float(iron.galerkin_block_spectrum(grams, matrix)["maximum"])
    source = dict(
        dimension=dimension,
        position=data["position"],
        root_blocks=root_blocks,
        inverse_blocks=inverse_blocks,
        operator=matrix,
        symmetric_action=symmetric_action,
        state_action=state_action,
        metric_action=lambda vector: metric @ vector,
        deflate=lambda vector: inverse @ vector,
        action=lambda vector: matrix @ vector,
    )
    return source, reference


def test_the_cholesky_certificate_recovers_the_dense_largest_quotient():
    """The certificate must reproduce a dense generalised eigenvalue.

    The bound holds exactly when ``mu0 I - Q^{1/2} G Q^{-1/2}`` is positive
    semidefinite, and that is decided by a factorization rather than by a
    residual that has to fall below the gap to one. A small dense problem is
    solved both ways: the certificate's largest quotient must agree with the
    dense eigensolver, and the smallest eigenvalue of the factored matrix must
    be positive with the reciprocal relation ``lambda = mu0 (1 - quotient)``.
    """
    from nova.biot import magnetisation as iron

    from scripts.iron_operator_bound.block_quotient import certify

    source, reference = certificate_source(0.9)
    result = certify(source, iterations=80, seed=7, label="synthetic")
    assert result["holds"]
    assert abs(result["maximum"] - reference) <= 1e-11 * abs(reference)
    assert np.isclose(
        result["lambda_min"], iron._MU0 * (1.0 - result["maximum"]), rtol=1e-12
    )
    assert result["eigen_residual"] <= 1e-11


def test_the_shifted_certificate_measures_an_operator_above_the_bound():
    """An indefinite reduced operator must yield the size of its excess.

    A factorization that fails at zero says the bound is broken and nothing
    more, which is why the certificate retries at positive shifts and halves
    the interval between the largest shift that fails and the smallest that
    succeeds. The operator is placed one part in a million above one here, so
    the shift bracket is narrow and the reading is checked against the dense
    eigensolver rather than against itself.
    """
    from nova.biot import magnetisation as iron

    from scripts.iron_operator_bound.block_quotient import certify

    excess = 1e-6
    source, reference = certificate_source(1.0 + excess)
    result = certify(
        source,
        iterations=80,
        seed=7,
        label="synthetic-above",
        shift_high=4.0 * excess * iron._MU0,
        bisections=30,
    )
    assert not result["holds"]
    assert result["lambda_min"] < 0.0
    assert abs(result["maximum"] - reference) <= 1e-11 * abs(reference)
    assert (
        result["shift_bracket"][0]
        <= -result["lambda_min"]
        <= result["shift_bracket"][1]
    )
    assert result["eigen_residual"] <= 1e-10
    # A single factor at an already measured shift must return the same
    # reading: a job recovering a written receipt pays for one factorization,
    # not for the bisection that found it.
    single = certify(
        source,
        iterations=80,
        seed=7,
        label="synthetic-above-single",
        shift_high=result["shift_bracket"][1],
        bisections=0,
    )
    assert not single["holds"]
    assert single["shift_bracket"] == [0.0, result["shift_bracket"][1]]
    assert abs(single["maximum"] - reference) <= 1e-11 * abs(reference)


def probe_cells(rows=4):
    """Return a column of four ``rows``-tall cells, tall relative to width."""
    width = 0.1
    height = 0.1 * rows
    return [
        np.asarray(
            [
                [0.0, cell * height],
                [width, cell * height],
                [width, (cell + 1) * height],
                [0.0, (cell + 1) * height],
            ]
        )
        for cell in range(4)
    ]


def test_the_patch_path_rebuilds_the_assembled_operator_exactly():
    """A block rebuilt from the affected cells must equal the owner's block.

    The patch path replaces the near-pair entries of a subset of cells in an
    assembled operator, and it is exact only if the mutual, the edge-against-
    volume moments and the volume potential are pairwise kernels that a
    restricted evaluation reproduces.  The owner's assembly over a four-cell
    column is rebuilt here for the whole column and for one cell alone, and
    both must reproduce the operator the owner produced.
    """
    from nova.biot import magnetisation as iron

    from scripts.iron_operator_bound import rung_probe as probe

    polygons = probe_cells()
    geometry = iron.linear_magnetisation_geometry(polygons)
    owner, _ = iron.linear_galerkin_cell_interaction(
        polygons, plan=iron._PLAN, order=probe.ORDER
    )
    count = len(polygons)
    everywhere = np.arange(len(geometry["atoms"]))
    fixed = probe.fixed_blocks(polygons, geometry, np.arange(count), everywhere)
    mutual = probe.edge_mutual(np.asarray(geometry["atoms"])[everywhere])
    whole = probe.block_operator(geometry, mutual, fixed)
    assert np.allclose(whole, owner, rtol=1e-12, atol=1e-18 * np.abs(owner).max())

    atom_cells, cell_atoms = probe.incidence(geometry, count)
    one = np.asarray([0])
    atoms = np.asarray(sorted(cell_atoms[0]))
    fixed = probe.fixed_blocks(polygons, geometry, one, atoms)
    mutual = probe.edge_mutual(np.asarray(geometry["atoms"])[atoms])
    block = probe.block_operator(geometry, mutual, fixed)
    rows = probe.operator_rows(count, one)
    assert np.allclose(block, owner[np.ix_(rows, rows)], rtol=1e-12, atol=1e-18)
    assert set(atom_cells[atoms[0]]) <= {0, 1}


def test_the_control_arm_reproduces_the_published_rung_and_raising_it_moves_the_block():
    """The control arm must equal the owner's block, and a raised rung must not.

    The control recomputes every pair a witness cell takes part in at its own
    published rung, so it is the positive control of the probe: if it does not
    reproduce the assembled block to rounding, a reading from a new rung cannot
    be attributed to the rung.  Raising the same pairs to 256 nodes must move
    the block, because these cells are four times taller than their separation
    and the span rule keeps their pairs well below the top rung.
    """
    from nova.biot import magnetisation as iron

    from scripts.iron_operator_bound import rung_probe as probe

    polygons = probe_cells()
    geometry = iron.linear_magnetisation_geometry(polygons)
    owner, _ = iron.linear_galerkin_cell_interaction(
        polygons, plan=iron._PLAN, order=probe.ORDER
    )
    selection = probe.witness_selection(geometry, [0])
    fixed = probe.fixed_blocks(
        polygons, geometry, selection["cells"], selection["atoms"]
    )
    rows = fixed["rows"]
    expected = owner[np.ix_(rows, rows)]
    control = probe.arm_block(geometry, selection, fixed, "control")
    assert np.allclose(
        control, expected, rtol=1e-12, atol=1e-18 * np.abs(expected).max()
    )
    assert probe.tiled_nodes(selection).max() < 256
    raised = probe.arm_block(geometry, selection, fixed, "rung256")
    difference = probe.block_difference(raised, control)
    assert difference["max_abs"] > 0.0
    assert difference["entries_changed"] > 0


def test_the_class_split_sums_to_the_whole_quadratic_form():
    """The four class sums must rebuild ``w.T Q G w`` from the cell blocks.

    The split reads ``Q G`` a row block at a time and then partitions the
    resulting cell-pair matrix.  The reference weights the operator by the same
    metric and takes the whole quadratic form in one product, so this fails if
    either the row-block product or the class sum departs from it.
    """
    from scripts.iron_operator_bound import term_split

    data = synthetic(seed=19)
    witness = np.random.default_rng(5).normal(size=data["dimension"])
    pairs = term_split.pair_quadratic(data, witness)
    weighted = cellwise(CELLS, data["metric_blocks"], witness)
    total = float(weighted @ data["action"](witness))
    assert np.isclose(pairs.sum(), total, rtol=1e-13, atol=0.0)
    klass = np.asarray(
        [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]], dtype=np.int8
    )
    split = term_split.class_excess(pairs, klass, witness, data)
    assert np.isclose(sum(split["numerator"]), total, rtol=1e-13, atol=0.0)
    assert np.isclose(
        sum(split["excess"]), split["total_excess"], rtol=1e-12, atol=1e-18
    )
    for index in range(4):
        assert np.isclose(
            split["numerator"][index],
            float(pairs[klass == index].sum()),
            rtol=1e-14,
            atol=0.0,
        )
    metric = float(witness @ data["metric_action"](witness))
    assert np.isclose(split["metric_total"], metric, rtol=1e-15, atol=0.0)


def test_the_recomputed_pair_blocks_reproduce_the_assembler():
    """A pair re-integrated here must reproduce the owner's own entry.

    The replacement arms add a *difference* to the published operator, so a
    pair whose orientation or kind this module reads differently from
    ``_linear_edge_mutual`` would move an entry the assembler never wrote.  The
    reference is the owner's mutual on the same atoms.
    """
    from scripts.iron_operator_bound import term_split

    atoms = np.asarray(
        [
            [[0.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [2.0, 0.0]],
            [[2.0, 0.0], [2.0, -1.0]],
            [[2.0, -1.0], [5.0, -1.0]],
            [[9.0, 4.0], [9.5, 4.0]],
        ]
    )
    first = np.asarray([0, 0, 0, 1, 2, 2, 0])
    second = np.asarray([1, 2, 3, 3, 3, 4, 4])
    check = term_split.check_against_owner(atoms, first, second)
    assert check["pairs"] == len(first)
    assert check["relative"] < 1e-13, check


def test_each_class_arm_patches_its_own_entries_and_no_others():
    """A class arm must move exactly the witness rows for that class.

    The operator is assembled here from the production mutual, and the arm is
    compared with a full reassembly whose class entries come from the refined
    mutual.  Three cells are placed to exercise every class at once: one shares
    an edge with the witness, one faces it across a gap, and one is far away.
    """
    from nova.biot import magnetisation as iron
    from scripts.iron_operator_bound import rung_probe
    from scripts.iron_operator_bound import term_split

    side = 0.9
    gap = 0.1

    def square(x):
        return np.asarray([[x, 0.0], [x + side, 0.0], [x + side, side], [x, side]])

    polygons = [square(0.0), square(side), square(2 * side + gap), square(20.0)]
    count = len(polygons)
    geometry = iron.linear_magnetisation_geometry(polygons)
    atoms = np.asarray(geometry["atoms"], dtype=np.float64)
    metric = term_split.instrument.gram_metric(np.asarray(geometry["gram"]))
    edge = geometry["edge_coefficient"].tocsr()
    index = np.arange(len(atoms))
    first = np.repeat(index, len(index))
    second = np.tile(index, len(index))

    def mutual(level):
        total = len(atoms)
        blocks = term_split.evaluate(atoms, first, second, level)
        matrix = np.zeros((2 * total, 2 * total))
        for pair, (one, other) in enumerate(zip(first, second, strict=True)):
            matrix[2 * one : 2 * one + 2, 2 * other : 2 * other + 2] = blocks[pair]
        return matrix

    def assemble(mutual_matrix):
        energy = np.asarray(edge @ mutual_matrix @ edge.T).reshape(count, 6, count, 6)
        inverse = np.linalg.inv(metric)
        return np.einsum("cij,cjkl->cikl", inverse, energy).reshape(
            6 * count, 6 * count
        )

    production = mutual(term_split.PRODUCTION)
    refined = mutual(term_split.REFINE_LEVELS["refined"])
    published = assemble(production)
    klass = term_split.classify(geometry, count)
    assert set(np.unique(klass)) == set(range(4))
    # A membership check alone cannot distinguish an adjacent/near precedence
    # inversion: both classes are present on this mesh, so every arm would
    # still replace something.  The four cells are placed one per class, so the
    # whole 4x4 matrix is known from their geometry and is asserted directly.
    SELF, ADJACENT, NEAR, FAR = range(4)
    expected_classes = np.asarray(
        [
            [SELF, ADJACENT, NEAR, FAR],
            [ADJACENT, SELF, NEAR, FAR],
            [NEAR, NEAR, SELF, FAR],
            [FAR, FAR, FAR, SELF],
        ]
    )
    assert np.array_equal(klass, expected_classes), klass
    # Cells 0 and 1 share an edge and also hold a near-qualified atom pair,
    # so their label is the precedence rule itself: this fails if ``near`` is
    # applied after ``adjacent``, whichever of the two wins the other pairs.
    near_pairs = term_split.near_cell_pairs(geometry, count)
    assert near_pairs[0, 1] and near_pairs[1, 0]
    assert klass[0, 1] == ADJACENT and klass[1, 0] == ADJACENT
    cells_of_atom, _ = rung_probe.incidence(geometry, count)
    witness = [0]
    source = dict(
        count=count,
        dimension=6 * count,
        operator=published,
        geometry=geometry,
        metric_blocks=metric,
        position=np.arange(6 * count),
    )
    rows = np.concatenate([np.arange(3), 3 * count + np.arange(3)])
    touched = np.zeros((6 * count, 6 * count), dtype=bool)
    touched[np.ix_(rows, np.arange(6 * count))] = True
    touched[np.ix_(np.arange(6 * count), rows)] = True
    for name in term_split.CLASSES:
        operator, receipt = term_split.replacement(
            source, geometry, witness, klass, name, "refined"
        )
        assert receipt["pairs"] > 0, name
        others = production.copy()
        wanted = term_split.CLASSES.index(name)
        for one in range(len(atoms)):
            for other in range(len(atoms)):
                if any(klass[0, owner] == wanted for owner in cells_of_atom[other]):
                    others[2 * one : 2 * one + 2, 2 * other : 2 * other + 2] = refined[
                        2 * one : 2 * one + 2, 2 * other : 2 * other + 2
                    ]
        expected = assemble(others)
        relative = np.abs(operator - expected).max() / max(
            np.abs(expected).max(), 1e-300
        )
        assert relative < 1e-6, (name, relative)
        outside = np.abs(operator - published)[~touched].max()
        assert outside < 1e-10 * max(np.abs(published).max(), 1e-300), (name, outside)


def test_the_energy_split_reads_the_metric_and_the_symmetrised_energy():
    """The witness split must read the metric it was given and the energy it formed.

    ``w.T Q G w`` equals ``w.T sym(QG) w`` for every state, its skew part
    vanishes identically, and ``mu0 w.T Q w`` is the denominator of the bound.
    The reference computes all three below from the metric blocks and the
    operator, so a split that weights with a different metric, or that reports
    an energy other than ``Q G w``, fails.  The metric quadratic is also read
    back against the reference at a tolerance a metric scaled by ``1 - 1e-6``
    cannot meet, which is the mutation this test exists to refuse.
    """
    from nova.biot import magnetisation as iron

    from scripts.iron_operator_bound import energy_split

    data = synthetic(seed=23)
    metric = np.asarray(data["metric_blocks"], dtype=np.float64)
    draw = np.random.default_rng(29).normal(size=(data["dimension"],) * 2)
    energy = (draw + draw.T) / 2.0
    operator = energy.copy()
    for cell in range(CELLS):
        rows = data["position"][ENTRIES * cell : ENTRIES * (cell + 1)]
        operator[rows] = np.linalg.inv(metric[cell]) @ energy[rows]
    data["operator"] = operator
    data["action"] = lambda vector: operator @ vector
    witness = np.random.default_rng(7).normal(size=data["dimension"])
    split = energy_split.witness_split(data, witness)
    weighted = cellwise(CELLS, data["metric_blocks"], witness)
    acting = np.asarray(data["action"](witness))
    metric_quadratic = float(weighted @ witness)
    expected_sym = float(weighted @ acting)
    assert abs(split["metric_quadratic"] - metric_quadratic) <= 1e-12 * abs(
        metric_quadratic
    )
    assert abs(split["sym"] - expected_sym) <= 1e-12 * abs(expected_sym)
    assert abs(split["mu0_metric"] - iron._MU0 * metric_quadratic) <= 1e-12 * abs(
        iron._MU0 * metric_quadratic
    )
    assert np.isclose(
        split["quotient"], expected_sym / (iron._MU0 * metric_quadratic), rtol=1e-12
    )
    assert split["skew_quadratic"] == 0.0
    assert split["skew_relative"] < 1e-10


def test_the_energy_split_reads_through_the_owner_modules():
    """The split must take its readers from the modules that own them.

    The witness-cell reader, the evidence constants and the largest-quotient
    reading each have one owner.  A copy in the split module drifts from the
    original the next time either side changes, so the split holds no
    definition of its own for any of them.
    """
    from pathlib import Path

    from scripts.iron_operator_bound import block_quotient, energy_split, term_split

    assert energy_split.witness_cells is term_split.witness_cells
    assert energy_split.LABEL == term_split.LABEL
    assert energy_split.OPERATOR == term_split.OPERATOR
    assert energy_split.ORDER == term_split.ORDER
    assert energy_split.WITNESS == term_split.WITNESS
    assert energy_split.certificate is block_quotient
    source = Path(energy_split.__file__).read_text()
    assert "def witness_cells" not in source
    assert "scipy.linalg" not in source
