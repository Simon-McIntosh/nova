"""Contract for the tiled, memory-bounded polygon operator build.

Three things have to hold for a tiled build to be worth having. It must give
the same operator the untiled kernel gives, whatever tile shape it picks. Its
peak footprint must follow the byte budget it was handed, not the size of the
problem. And every kernel call must have the same array shape, because a shape
that depends on the data cannot be batched onto an accelerator later -- that is
the property being protected here, so it is asserted directly rather than
inferred from timings.
"""

import numpy as np
import pytest

from nova.biot import polygon
from nova.biot.polygon import polygon_greens
from nova.biot.tiledassembly import (
    COMPONENTS,
    TilePlan,
    assemble,
    plan_tiles,
    tile_coupling,
)

zarr = pytest.importorskip("zarr")


def hexagon(r0, z0, radius=0.06):
    """Return regular hexagon vertices, counter-clockwise."""
    angle = np.pi / 6 + np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    return np.column_stack([r0 + radius * np.cos(angle), z0 + radius * np.sin(angle)])


def clipped(r0, z0, radius=0.06):
    """Return a wall-clipped cell: the same hexagon with a corner cut off."""
    return np.delete(hexagon(r0, z0, radius), 2, axis=0)


def mesh(count=11):
    """Return a small mixed-shape cell set and the matching target points."""
    offset = np.linspace(-0.3, 0.3, count)
    sections = [
        clipped(6.2 + d, 0.15 * s) if i % 3 == 0 else hexagon(6.2 + d, 0.15 * s)
        for i, (d, s) in enumerate(zip(offset, np.cos(3.0 * offset)))
    ]
    target_r = 6.2 + np.linspace(-0.35, 0.35, count + 2)
    target_z = 0.1 * np.sin(5.0 * target_r)
    return sections, target_r, target_z


def reference(target_r, target_z, sections):
    """Return the (T, S) coupling from the untiled per-section kernel."""
    stack = [polygon_greens(target_r, target_z, section) for section in sections]
    return tuple(np.column_stack([column[i] for column in stack]) for i in range(3))


def test_a_tile_reproduces_the_untiled_kernel():
    """Batching sections into one padded call is a packing change, not a physics one."""
    sections, target_r, target_z = mesh()
    edge, weight, norm = polygon.pad_batch(sections)
    computed = tile_coupling(target_r, target_z, edge, weight, norm, block=7)
    for got, want in zip(computed, reference(target_r, target_z, sections)):
        np.testing.assert_allclose(
            got, want, rtol=1e-9, atol=1e-12 * np.max(np.abs(want))
        )


def test_padding_sections_to_a_common_edge_count_changes_nothing():
    """A four-corner cell padded to seven edges must couple like a four-corner cell."""
    sections, target_r, target_z = mesh(5)
    narrow = polygon.pad_batch(sections)
    wide = polygon.pad_batch(sections, edge_count=9)
    assert wide[0].shape[0] == 9
    for got, want in zip(
        tile_coupling(target_r, target_z, *wide),
        tile_coupling(target_r, target_z, *narrow),
    ):
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0.0)


def test_every_kernel_call_in_a_tile_has_the_same_shape(monkeypatch):
    """Fixed shapes, including the ragged tail -- the precondition for batching."""
    sections, target_r, target_z = mesh(7)
    edge, weight, norm = polygon.pad_batch(sections)
    shapes = []
    original = polygon._psi_gradient

    def record(r, z, edge, weight, *args, **kwargs):
        shapes.append((r.shape, edge.shape, weight.shape))
        return original(r, z, edge, weight, *args, **kwargs)

    monkeypatch.setattr(polygon, "_psi_gradient", record)
    tile_coupling(target_r, target_z, edge, weight, norm, block=8)
    assert len(shapes) > 1
    assert len(set(shapes)) == 1
    assert shapes[0][0] == (8, 1)


@pytest.mark.parametrize("budget", [1 << 20, 8 << 20, 64 << 20])
def test_the_tile_plan_respects_its_byte_budget(budget):
    """Peak footprint is a parameter of the build, not a consequence of its size."""
    plan = plan_tiles(2000, 2000, budget_bytes=budget)
    assert plan.peak_bytes <= budget
    assert plan.target_tile >= 1 and plan.source_tile >= 1


def test_a_hundredfold_larger_problem_costs_more_tiles_not_more_memory():
    """The whole point: growth lands in the tile COUNT, not the tile."""
    budget = 8 << 20
    small = plan_tiles(200, 200, budget_bytes=budget)
    large = plan_tiles(20000, 20000, budget_bytes=budget)
    assert small.tile_count(200, 200) == 1  # fits whole, below the budget
    assert large.peak_bytes <= budget
    assert large.tile_count(20000, 20000) > 1000


def test_the_tiles_of_a_plan_cover_the_matrix_exactly_once():
    """No pair evaluated twice, none missed -- including the ragged edges."""
    plan = TilePlan(target_tile=4, source_tile=3, block=8, n_panels=2, n_nodes=8)
    seen = np.zeros((13, 7), dtype=int)
    for rows, columns in plan.tiles(13, 7):
        seen[rows, columns] += 1
    assert np.all(seen == 1)


def test_a_streamed_build_matches_the_untiled_operator(tmp_path):
    """End to end: the store holds what the per-section kernel would have built."""
    sections, target_r, target_z = mesh()
    plan = plan_tiles(target_r.size, len(sections), budget_bytes=1 << 20)
    path = tmp_path / "coupling.zarr"
    assemble(path, target_r, target_z, sections, plan=plan)
    store = zarr.open_group(str(path), mode="r")
    for name, want in zip(COMPONENTS, reference(target_r, target_z, sections)):
        got = np.asarray(store[name][:])
        assert got.shape == want.shape
        np.testing.assert_allclose(
            got, want, rtol=1e-9, atol=1e-12 * np.max(np.abs(want))
        )


def test_the_store_is_chunked_to_the_tile(tmp_path):
    """One tile per chunk is what lets disjoint workers write without coordination."""
    sections, target_r, target_z = mesh()
    plan = plan_tiles(target_r.size, len(sections), budget_bytes=1 << 20)
    path = tmp_path / "coupling.zarr"
    assemble(path, target_r, target_z, sections, plan=plan)
    store = zarr.open_group(str(path), mode="r")
    for name in COMPONENTS:
        assert store[name].chunks == (plan.target_tile, plan.source_tile)


@pytest.mark.slow
def test_a_pooled_build_matches_a_serial_one(tmp_path):
    """Workers own disjoint chunks, so the result cannot depend on the pool size."""
    sections, target_r, target_z = mesh(9)
    plan = TilePlan(target_tile=3, source_tile=2, block=8, n_panels=4, n_nodes=8)
    serial, pooled = tmp_path / "serial.zarr", tmp_path / "pooled.zarr"
    assemble(serial, target_r, target_z, sections, plan=plan, workers=1)
    assemble(pooled, target_r, target_z, sections, plan=plan, workers=3)
    one, many = (zarr.open_group(str(p), mode="r") for p in (serial, pooled))
    for name in COMPONENTS:
        np.testing.assert_array_equal(
            np.asarray(one[name][:]), np.asarray(many[name][:])
        )


_STRIP_WIDTH = 0.009375
_STRIP_LENGTH = 0.6096

# The span-scaled near-pair rule is measured against the demagnetisation bound
# on two strip families.  On the single-column strip (one cell across, 8 to 1
# cells along the 609.6 mm length) the quotient stays at or below the bound at
# every cell aspect from 16.3 to 130.  On the four-column strip (four cells
# across, eight along, cell aspect set by the vertical size) it stays at or
# below the bound from aspect 4 to 12; aspect 16.3 and above is reported as
# measured and is outside what this test asserts.
# The sweeps are numerical measurements (each case costs a solve pair of 19 to
# 120 s), so every case carries the slow marker except the four-column
# aspect-12 one.  That case uses a two-row strip, which keeps the cell aspect
# and the breach at a third of the eight-row assembly cost, and it runs in the
# default lane: it fails on the constant-2 rule, which asks for the base order
# at that elongation, so the default lane guards the span-scaled count rather
# than only the ladder.
_SINGLE_COLUMN_ALONG = (
    pytest.param(8, marks=pytest.mark.slow),
    pytest.param(4, marks=pytest.mark.slow),
    pytest.param(1, marks=pytest.mark.slow),
    pytest.param(2, marks=pytest.mark.slow),
)
_FOUR_COLUMN_ASPECTS = (4.0, 6.0, 8.128, 10.0)


def elongated_strip(along=8):
    """Return a thin strip meshed into cells that span many separations.

    The delivered edge rule integrates a near atom pair at a fixed node count,
    which is the right rule for a compact cell and not resolved for a cell whose
    own atoms are many separations long. This strip is that geometry at a size
    the CPU solves in seconds: a 9.375 mm wide annulus about 0.61 m long, the
    proportions of the thin iron limb whose cells carry the graded operator's
    excess.
    """
    shapely = pytest.importorskip("shapely")
    from nova.biot.magnetisation import CellSizeField, _mesh

    region = shapely.box(4.9, 0.0, 4.9 + _STRIP_WIDTH, _STRIP_LENGTH)
    field = CellSizeField(
        lambda radial: _STRIP_WIDTH, lambda vertical: _STRIP_LENGTH / along
    )
    return _mesh(region, field)


def four_column_strip(aspect, rows=8):
    """Return the wide strip family, four cells across by ``rows`` along.

    Each cell is one strip width across and ``aspect`` widths tall, so the
    measured cell aspect is the argument.  This is the family on which the
    ladder's quotient reaches the bound from above as the aspect grows.  A
    shorter strip keeps the cell aspect and the breach while assembling faster
    than the eight-row family, which is what the default lane needs.
    """
    shapely = pytest.importorskip("shapely")
    from nova.biot.magnetisation import CellSizeField, _mesh

    dz = _STRIP_WIDTH * aspect
    region = shapely.box(4.9, 0.0, 4.9 + 4 * _STRIP_WIDTH, rows * dz)
    field = CellSizeField(lambda radial: _STRIP_WIDTH, lambda vertical: dz)
    return _mesh(region, field)


def edge_bound(cells):
    """Return the affine interaction's spectrum and its eigen-residual."""
    from nova.biot import magnetisation as iron

    operator, blocks = iron.linear_galerkin_cell_interaction(
        cells.polygons, plan=iron._PLAN
    )
    spectrum = iron.galerkin_block_spectrum(blocks, operator, witness=True)
    metric = spectrum["metric"]
    energy = metric @ np.asarray(operator) / iron._MU0
    energy = (energy + energy.T) / 2
    vector = spectrum["witness"]
    residual = float(
        np.linalg.norm(energy @ vector - spectrum["maximum"] * (metric @ vector))
        / np.linalg.norm(energy @ vector)
    )
    return spectrum, residual


@pytest.mark.parametrize("along", _SINGLE_COLUMN_ALONG)
def test_the_span_rule_holds_the_bound_on_single_column_strips(along, monkeypatch):
    """The affine interaction stays dissipative on cells whose atoms are long.

    A near atom pair is integrated at a node count chosen from the pair's
    elongation, so a cell whose facing span crosses many separations is resolved
    rather than aliased. The rule that holds one node count for every near pair
    reads above the demagnetisation bound here; the span-scaled rule reads below
    the bound by the margin the converged rule leaves.  Aspects run from 16.3
    (eight cells along) to 130 (one cell along).  Every case carries the slow
    marker.
    """
    import shapely

    from nova.biot import tiledassembly

    cells = elongated_strip(along)
    bodies = [shapely.Polygon(polygon) for polygon in cells.polygons]
    assert len(bodies) >= 2
    aspect = [
        max(body.bounds[2] - body.bounds[0], body.bounds[3] - body.bounds[1])
        / min(body.bounds[2] - body.bounds[0], body.bounds[3] - body.bounds[1])
        for body in bodies
    ]
    assert min(aspect) > 8.0

    repaired, repaired_residual = edge_bound(cells)
    resolution = getattr(tiledassembly, "_EDGE_ATOM_RESOLUTION", 0.0)
    with monkeypatch.context() as patch:
        if resolution > 0.0:
            patch.setattr(tiledassembly, "_EDGE_ATOM_RESOLUTION", 0.0)
        delivered, delivered_residual = edge_bound(cells)
    assert repaired_residual < 1e-9
    assert delivered_residual < 1e-9
    assert repaired["maximum"] <= 1.0
    assert delivered["maximum"] > 1.0 + delivered_residual


@pytest.mark.slow
@pytest.mark.parametrize("aspect", _FOUR_COLUMN_ASPECTS)
def test_the_span_rule_holds_the_bound_on_four_column_strips(aspect):
    """The span-scaled rule holds the bound on the wide strip family.

    Four cells across by eight along, with the vertical cell size setting the
    aspect. This is the family where the quotient climbs through the bound as
    the aspect grows, so the asserted range stops at 12. Above it the single
    count diverges and the measurement is reported rather than asserted: the
    rule holds to aspect 65, where it reads 0.99999985, and exceeds the bound at
    aspect 130, where the 408 nodes it asks for are capped by the ladder's
    256-node top rung.
    """
    import shapely

    cells = four_column_strip(aspect)
    bodies = [shapely.Polygon(polygon) for polygon in cells.polygons]
    assert len(bodies) >= 32
    measured = [
        max(body.bounds[2] - body.bounds[0], body.bounds[3] - body.bounds[1])
        / min(body.bounds[2] - body.bounds[0], body.bounds[3] - body.bounds[1])
        for body in bodies
    ]
    assert abs(np.median(measured) - aspect) < 1e-6

    spectrum, residual = edge_bound(cells)
    assert residual < 1e-9
    assert spectrum["maximum"] <= 1.0 + residual


def test_the_span_rule_holds_the_bound_at_four_column_aspect_12(monkeypatch):
    """The rule engages where the base order and the constant-2 rule do not.

    A four-column strip whose cells are twelve separations long asks the
    constant-2 rule for twenty-four nodes, the base order, so no near pair is
    raised and the operator reads above the demagnetisation bound.  The
    span-scaled count asks for 38 nodes, taking the 48-node rung, and reads the
    converged margin below the bound.  Two rows keep the cell aspect and the
    breach at a third of the eight-row assembly cost, and the case carries no
    slow marker because it is the one that fails on the constant-2 rule alone.
    """
    import shapely

    from nova.biot import tiledassembly

    aspect = 12.0
    cells = four_column_strip(aspect, rows=2)
    bodies = [shapely.Polygon(polygon) for polygon in cells.polygons]
    assert len(bodies) >= 8
    measured = [
        max(body.bounds[2] - body.bounds[0], body.bounds[3] - body.bounds[1])
        / min(body.bounds[2] - body.bounds[0], body.bounds[3] - body.bounds[1])
        for body in bodies
    ]
    assert abs(np.median(measured) - aspect) < 1e-6

    spectrum, residual = edge_bound(cells)
    with monkeypatch.context() as patch:
        patch.setattr(tiledassembly, "_EDGE_ATOM_RESOLUTION", 2.0)
        constant_two, constant_two_residual = edge_bound(cells)
    assert residual < 1e-9
    assert constant_two_residual < 1e-9
    assert spectrum["maximum"] <= 1.0 + residual
    assert constant_two["maximum"] > 1.0 + constant_two_residual
