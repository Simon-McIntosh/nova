"""Tiled, memory-bounded assembly of a polygon-section interaction operator.

The interaction between a set of sources and a set of targets is a pair space,
and every pair is independent. What makes the build hard is not the arithmetic
but the two ways it can go wrong at scale:

*Memory.* A dense (target, source) block for a 2000-cell plasma mesh is 32 MB
per component and the kernel's own quadrature temporaries are a multiple of
that again, so the natural "evaluate the whole thing" formulation is bounded by
RAM rather than by time. :func:`plan_tiles` inverts that: it takes a byte
budget and returns the tile shape that fits inside it, so the peak footprint is
a parameter of the build rather than a consequence of the problem size.

*Shape.* Sections differ -- a hexagonal plasma cell has six corners, a cell
clipped by the first wall has four or seven -- and a kernel whose array shapes
depend on the data cannot be batched, vectorised across pairs, or handed to an
accelerator. :func:`nova.biot.polygon.pad_batch` pads every section to a common
edge count with zero-weight edges, and :func:`tile_coupling` pads the ragged
tail of the pair list, so EVERY kernel call in a build has the identical shape
``(block, nodes)``. That is the property that makes the same code path a
candidate for ``vmap``/sharding; nothing here branches on a target's distance,
a section's corner count, or a tile's position.

The tiles are written straight into a zarr store, one tile per chunk, so a
worker holds one tile and the assembled operator never exists in memory as a
whole. Tiles are disjoint chunks, which is what lets a process pool write
concurrently without coordination.

*Backends.* :func:`tile_coupling` evaluates a tile with numpy, distributed over
cores by a process pool. :func:`tile_evaluator` traces the fixed-node ring
quadrature or the exact finite-section moment rows through JAX, so ``scan`` over
blocks bounds the working set and ``vmap`` over the same blocks fills a device.
Because the shapes are padded, the trace is compiled once for a whole build.

The registry also exposes packed closed-ring and finite-arc kernels for numerical
parity, differentiation and compile-resource diagnostics. Section operators use
the nine-row unpaired exact finite-section kernel when that policy is selected,
while finite arcs retain their geometry-specific host path. Every compile is keyed
by each static shape, including edge count.

*The compile.* :func:`tile_evaluator` memoises on that complete executable
identity, and geometry is an argument rather than a constant, so moving a section
does not force a retrace. The production evaluator selects a fixed persistent
cache explicitly, allowing its executable to outlive the process that produced
it without inheriting a caller's JAX cache. Neither cache changes arithmetic or
makes a diagnostic kernel a supported product route.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import functools
import math
import os
import pathlib
from typing import Iterator

import numpy as np
import zarr


from nova.biot.polygon import _BLOCK, _held_edge, _phi_rule, pad_batch
from nova.biot.polygonanalytic import packed_analytic_greens, packed_analytic_moments
from nova.biot.polygonarc import packed_arc_greens
from nova.biot.sheet import packed_sheet_end_scale, packed_sheet_field
from nova.geometry.segment import point_to_segment_distance
from nova.jax.config import Precision, resolve_precision

COMPONENTS = ("Psi", "Br", "Bz")
MOMENT_COMPONENTS = (
    "Psi",
    "PsiR",
    "PsiZ",
    "Br",
    "BrR",
    "BrZ",
    "Bz",
    "BzR",
    "BzZ",
)
ARC_COMPONENTS = ("Ar", "Aphi", "Br", "Bphi", "Bz")
SHEET_COMPONENTS = ("Br", "Bz")

# What a tile can be evaluated WITH: the fixed-node phi rule the operator is
# validated against, or the closed-form reduction.  Only the traced backend carries
# the second -- the host route to it keeps its own value-dependent shortcuts and is
# nova.biot.polygonanalytic.polygon_analytic_greens.
KERNELS = ("quadrature", "closed", "moments")

# Live (block x nodes) float64 temporaries inside one edge-limit of the
# gradient kernel, counted from the expression tree.  Used to size the
# quadrature working set against a byte budget; an over-estimate costs a
# smaller tile, never a failure.
_LIVE_TEMPORARIES = 24

# Values of NOVA_COMPILATION_CACHE that mean "compile in every process".
_CACHE_OFF = frozenset({"", "0", "off", "false", "no", "none"})

# Ceiling on the on-disk executable cache.  JAX evicts least-recently-used
# entries to stay under it, so an unattended cache cannot grow without bound in
# a home directory; -1 (JAX's own default) would let it.
_CACHE_LIMIT = 2 << 30

# The production graph has one cache identity across every process.  Its parent
# follows the platform cache-home convention, but its namespace and JAX policy
# are fixed here rather than inherited from JAX_COMPILATION_CACHE_DIR or
# NOVA_COMPILATION_CACHE.
_PRODUCTION_CACHE_NAMESPACE = ("nova", "production-forward")
_PRODUCTION_MIN_COMPILE_SECONDS = 1.0

# How many compiled tile kernels are kept warm.  Each holds an executable and,
# on a device, its buffers -- so this is a memory ceiling as much as a hit rate,
# and a build uses one plan.
_WARM_EVALUATORS = 8


@dataclass(frozen=True)
class TilePlan:
    """Tile shape and quadrature block that fit a build inside a byte budget."""

    target_tile: int
    source_tile: int
    block: int
    n_panels: int
    n_nodes: int

    @property
    def quadrature_bytes(self) -> int:
        """Return the kernel working set for one block of pairs."""
        return _LIVE_TEMPORARIES * self.block * self.n_panels * self.n_nodes * 8

    @property
    def tile_bytes(self) -> int:
        """Return the output footprint of one tile, all components."""
        return len(COMPONENTS) * self.target_tile * self.source_tile * 8

    @property
    def peak_bytes(self) -> int:
        """Return the peak footprint of one worker."""
        return self.quadrature_bytes + self.tile_bytes

    def tiles(self, n_target: int, n_source: int) -> Iterator[tuple[slice, slice]]:
        """Yield the (target, source) slice pair of every tile, row-major."""
        for start in range(0, n_target, self.target_tile):
            for column in range(0, n_source, self.source_tile):
                yield (
                    slice(start, min(start + self.target_tile, n_target)),
                    slice(column, min(column + self.source_tile, n_source)),
                )

    def tile_count(self, n_target: int, n_source: int) -> int:
        """Return the number of tiles a build of this shape decomposes into."""
        return math.ceil(n_target / self.target_tile) * math.ceil(
            n_source / self.source_tile
        )


@dataclass(frozen=True)
class CompilationCacheConfiguration:
    """Explicit persistent-cache identity carried by a compiled production route."""

    directory: pathlib.Path
    minimum_compile_seconds: float
    maximum_bytes: int

    @property
    def resolved_directory(self) -> pathlib.Path:
        """Return the absolute directory shared by independently started processes."""
        return self.directory.expanduser().resolve()

    def receipt(self) -> dict[str, object]:
        """Return the complete configuration suitable for a production receipt."""
        return {
            "selection": "fixed_persistent",
            "explicit": True,
            "directory": str(self.directory),
            "resolved_directory": str(self.resolved_directory),
            "minimum_compile_seconds": self.minimum_compile_seconds,
            "maximum_bytes": self.maximum_bytes,
        }


def plan_tiles(
    n_target: int,
    n_source: int,
    *,
    budget_bytes: int,
    n_panels: int = 16,
    n_nodes: int = 48,
    block: int = _BLOCK,
) -> TilePlan:
    """Return the largest tile whose working set fits ``budget_bytes``.

    The budget is per worker: a pool of ``n`` processes needs ``n`` times this.
    The quadrature block is a cache decision, not a capacity one -- it is set by
    the kernel and only shrunk here if a budget is too small to hold even one
    block, which is the one case where the tile cannot absorb the pressure.
    """
    while (
        block > 1
        and _LIVE_TEMPORARIES * block * n_panels * n_nodes * 8 > budget_bytes // 2
    ):
        block //= 2
    working = _LIVE_TEMPORARIES * block * n_panels * n_nodes * 8
    pairs = max((budget_bytes - working) // (len(COMPONENTS) * 8), 1)
    side = max(int(math.isqrt(int(pairs))), 1)
    source_tile = min(n_source, side)
    target_tile = min(n_target, max(int(pairs) // source_tile, 1))
    return TilePlan(target_tile, source_tile, block, n_panels, n_nodes)


def tile_coupling(
    target_r: np.ndarray,
    target_z: np.ndarray,
    edge: np.ndarray,
    weight: np.ndarray,
    norm: np.ndarray,
    *,
    n_panels: int = 16,
    n_nodes: int = 48,
    block: int = _BLOCK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the ``(psi, Br, Bz)`` sub-matrices of one tile, shape (T, S).

    ``target_r, target_z`` are ``(T,)``; ``edge`` is ``(E, 4, S)``, ``weight``
    ``(E, S)`` and ``norm`` ``(S,)`` from
    :func:`~nova.biot.polygon.pad_batch`. The pair list is padded up to a whole
    number of blocks, so every kernel call sees exactly ``(block, panels x
    nodes)`` -- including the last one, and including a tile at the edge of the
    matrix that holds fewer sources than the tile width.
    """
    from nova.biot.polygon import _psi_gradient

    target_r = np.asarray(target_r, dtype=np.float64)
    target_z = np.asarray(target_z, dtype=np.float64)
    n_target, n_source = target_r.size, norm.size
    pairs = n_target * n_source
    padded = math.ceil(pairs / block) * block
    index = np.zeros(padded, dtype=np.intp)
    index[:pairs] = np.arange(pairs)
    target_index, source_index = np.divmod(index, n_source)

    phi, wts = _phi_rule(n_panels, n_nodes)
    cosp, sinp = np.cos(phi), np.sin(phi)
    sin2p, w_cos = np.sin(2.0 * phi), wts * cosp

    flat = np.empty((3, padded))
    for start in range(0, padded, block):
        stop = start + block
        rows = target_index[start:stop]
        columns = source_index[start:stop]
        flat[:, start:stop] = _psi_gradient(
            target_r[rows][:, None],
            target_z[rows][:, None],
            edge[:, :, columns][..., None],
            weight[:, columns],
            cosp,
            sinp,
            sin2p,
            w_cos,
            norm[columns],
        )
    psi, dpsi_dr, dpsi_dz = flat[:, :pairs].reshape(3, n_target, n_source)
    two_pi_r = 2.0 * np.pi * target_r[:, None]
    return psi, -dpsi_dz / two_pi_r, dpsi_dr / two_pi_r


def _pair_blocks(n_target: int, n_source: int, block: int) -> tuple:
    """Return the ``(rows, columns)`` of the pair list, padded into whole blocks.

    Shape ``(pairs // block, block)``: the trailing pad repeats pair zero, whose
    result is discarded, so the block count is the only thing that varies with
    the tile and every block is identical in shape.
    """
    pairs = n_target * n_source
    padded = math.ceil(pairs / block) * block
    index = np.zeros(padded, dtype=np.int32)
    index[:pairs] = np.arange(pairs)
    rows, columns = np.divmod(index, n_source)
    return rows.reshape(-1, block), columns.reshape(-1, block)


def _device_blocks(plan: TilePlan, devices: int) -> tuple[np.ndarray, np.ndarray]:
    """Return pair blocks split evenly across ``devices``, padding with pair zero."""
    rows, columns = _pair_blocks(plan.target_tile, plan.source_tile, plan.block)
    remainder = len(rows) % devices
    if remainder:
        padding = devices - remainder
        rows = np.concatenate([rows, np.zeros((padding, plan.block), dtype=rows.dtype)])
        columns = np.concatenate(
            [columns, np.zeros((padding, plan.block), dtype=columns.dtype)]
        )
    if devices == 1:
        return rows, columns
    return (
        rows.reshape(devices, -1, plan.block),
        columns.reshape(devices, -1, plan.block),
    )


def _traced_psi_gradient(jnp, r, z, edge, weight, cosp, sinp, sin2p, w_cos, norm):
    """Return ``(psi, dpsi_dr, dpsi_dz)`` per ampere, traced instead of executed.

    A transcription of :func:`nova.biot.polygon._psi_gradient` -- the same
    antiderivative and the same closed-form target derivatives -- into whichever
    array namespace ``jnp`` is, with the accumulators carried functionally rather
    than mutated. The edge and limit loops are over STATIC bounds, so a trace
    unrolls them and the compiled kernel holds no control flow at all.
    """

    a_hat = da_dr = da_dz = jnp.zeros(r.shape[0], dtype=r.dtype)
    rc = r * cosp
    s = r * sinp
    s2 = s * s
    dg2_dr = 2.0 * s * sinp
    for index in range(edge.shape[0]):
        edge_weight = weight[index]
        ra, za, rb, zb = _held_edge(jnp, edge[index], edge_weight != 0.0, r, z)
        b1 = (rb - ra) / (zb - za)
        a02 = 1.0 + b1 * b1
        a0 = jnp.sqrt(a02)
        a03 = a02 * a0
        for u, endpoint_r, s_lim in (
            (zb - z, rb, 1.0),
            (za - z, ra, -1.0),
        ):
            rmc = endpoint_r - rc
            r1mc = rmc - b1 * u
            g2 = u * u + s2
            b2 = r1mc * r1mc + a02 * s2
            d = jnp.sqrt(g2 + rmc * rmc)
            cap_gamma = u + b1 * rmc
            ash1 = jnp.arcsinh(rmc / jnp.sqrt(g2))
            ash2 = jnp.arcsinh(cap_gamma / jnp.sqrt(b2))
            numer3 = u * rmc - b1 * g2
            at3 = jnp.arctan(numer3 / (s * d))
            coef2 = (b2 + 2.0 * a02 * rc * r1mc) / (2.0 * a03)
            g = (
                cap_gamma * d / (2.0 * a02)
                + u * rc * ash1
                + coef2 * ash2
                - 0.5 * r * r * sin2p * at3
            )
            b2_d = b2 * a0 * d
            g2_b2 = g2 * b2
            dd_dz = -u / d
            dash1_dz = rmc * u / (g2 * d)
            dash2_dz = -(b2 + cap_gamma * r1mc * b1) / b2_d
            dat3_dz = s * ((2.0 * b1 * u - rmc) * d + numer3 * u / d) / g2_b2
            dcoef2_dz = (2.0 * r1mc * b1 + 2.0 * a02 * rc * b1) / (2.0 * a03)
            dg_dz = (
                (-d + cap_gamma * dd_dz) / (2.0 * a02)
                + rc * (u * dash1_dz - ash1)
                + dcoef2_dz * ash2
                + coef2 * dash2_dz
                - 0.5 * r * r * sin2p * dat3_dz
            )
            dd_dr = (s * sinp - rmc * cosp) / d
            dgamma_dr = -b1 * cosp
            dash1_dr = -(cosp * g2 + rmc * s * sinp) / (g2 * d)
            db2_dr = a02 * dg2_dr - 2.0 * r1mc * cosp
            dash2_dr = (dgamma_dr * b2 - 0.5 * cap_gamma * db2_dr) / b2_d
            dnumer3_dr = -u * cosp - b1 * dg2_dr
            dat3_dr = (dnumer3_dr * s * d - numer3 * (sinp * d + s * dd_dr)) / g2_b2
            dcoef2_dr = (db2_dr + 2.0 * a02 * cosp * (r1mc - rc)) / (2.0 * a03)
            dg_dr = (
                (dgamma_dr * d + cap_gamma * dd_dr) / (2.0 * a02)
                + u * (cosp * ash1 + rc * dash1_dr)
                + dcoef2_dr * ash2
                + coef2 * dash2_dr
                - r * sin2p * (at3 + 0.5 * r * dat3_dr)
            )
            scale = -s_lim * edge_weight
            a_hat = a_hat + scale * (g @ w_cos)
            da_dr = da_dr + scale * (dg_dr @ w_cos)
            da_dz = da_dz + scale * (dg_dz @ w_cos)
    radius = r[:, 0]
    return (
        norm * radius * a_hat,
        norm * (a_hat + radius * da_dr),
        norm * radius * da_dz,
    )


def _fill_sheet_tile(
    plan: TilePlan, target_r, target_z, start_r, start_z, end_r, end_z
):
    """Return one edge-sheet tile grown to the fixed target/source shape."""
    n_target, n_source = np.size(target_r), np.size(start_r)
    if n_target > plan.target_tile or n_source > plan.source_tile:
        raise ValueError(
            f"tile ({n_target}, {n_source}) exceeds the configured shape "
            f"({plan.target_tile}, {plan.source_tile})"
        )
    rows = np.zeros(plan.target_tile, dtype=np.intp)
    rows[:n_target] = np.arange(n_target)
    columns = np.zeros(plan.source_tile, dtype=np.intp)
    columns[:n_source] = np.arange(n_source)
    return tuple(
        np.ascontiguousarray(value, dtype=np.float64)[index]
        for value, index in (
            (target_r, rows),
            (target_z, rows),
            (start_r, columns),
            (start_z, columns),
            (end_r, columns),
            (end_z, columns),
        )
    )


@functools.lru_cache(maxsize=_WARM_EVALUATORS)
def _warm_sheet_evaluator(
    plan: TilePlan,
    batched: bool,
    devices: int,
    precision: Precision,
    compilation: CompilationCacheConfiguration,
) -> TileEvaluator:
    """Trace and compile the edge-sheet closed form for one tile shape."""
    import jax
    import jax.numpy as jnp

    if devices != 1:
        raise ValueError("the sheet tile evaluates on one device")
    rows, columns = _device_blocks(plan, devices)
    index = (jnp.asarray(rows), jnp.asarray(columns))

    def one_block(target_r, target_z, start_r, start_z, end_r, end_z, rows, columns):
        """Return the two edge-sheet field components of one padded pair block."""
        radial, height = packed_sheet_field(
            jnp,
            jnp.take(target_r, rows),
            jnp.take(target_z, rows),
            jnp.take(start_r, columns),
            jnp.take(start_z, columns),
            jnp.take(end_r, columns),
            jnp.take(end_z, columns),
        )
        return jnp.stack([radial, height])

    def over_blocks(*arguments):
        geometry = arguments[:-2]
        rows, columns = arguments[-2:]
        if batched:
            return jax.vmap(one_block, in_axes=(None,) * len(geometry) + (0, 0))(
                *geometry, rows, columns
            )

        def step(carry, block):
            return carry, one_block(*geometry, *block)

        return jax.lax.scan(step, None, (rows, columns))[1]

    compiled = jax.jit(lambda *geometry: over_blocks(*geometry, *index))
    return TileEvaluator(
        compiled,
        plan,
        batched=batched,
        name="sheet",
        geometry="sheet",
        components=SHEET_COMPONENTS,
        precision=precision,
        compilation=compilation,
    )


def sheet_edge_field(
    target_r: np.ndarray,
    target_z: np.ndarray,
    start_r: np.ndarray,
    start_z: np.ndarray,
    end_r: np.ndarray,
    end_z: np.ndarray,
    *,
    plan: TilePlan,
    batched: bool = False,
    precision: Precision | str = Precision.DOUBLE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(B_R, B_Z)`` per unit sheet current over every (target, edge).

    The arrays are ``(target, edge)`` [T per A/m]. The build walks
    :meth:`TilePlan.tiles` through one compiled kernel, so the compile is a cost of
    the tile shape rather than of the edge count.
    """
    target_r = np.ascontiguousarray(target_r, dtype=np.float64).reshape(-1)
    target_z = np.ascontiguousarray(target_z, dtype=np.float64).reshape(-1)
    geometry = tuple(
        np.ascontiguousarray(value, dtype=np.float64).reshape(-1)
        for value in (start_r, start_z, end_r, end_z)
    )
    shape = (target_r.size, geometry[0].size)
    evaluator = _warm_sheet_evaluator(
        plan,
        batched,
        1,
        resolve_precision(precision, Precision.DOUBLE),
        configure_production_compilation_cache(),
    )
    radial = np.empty(shape)
    height = np.empty(shape)
    for rows, columns in plan.tiles(*shape):
        tile = evaluator(
            target_r[rows],
            target_z[rows],
            *(value[columns] for value in geometry),
        )
        radial[rows, columns] = tile[0]
        height[rows, columns] = tile[1]
    return radial, height


@dataclass(frozen=True)
class CellEdges:
    """A cell mesh's unique undirected edges and each cell's signed incidence.

    ``coefficient_r`` and ``coefficient_z`` are ``(cells, edges)``: the sheet
    current an edge carries per unit ``M_R`` and per unit ``M_Z`` of the cell it
    bounds, ``K_phi = M_Z n_R - M_R n_Z`` with ``n`` the cell's outward normal. A
    shared edge is one column, so two neighbours appear on it with opposite signs
    and the net sheet is the magnetisation difference.
    """

    start_r: np.ndarray
    start_z: np.ndarray
    end_r: np.ndarray
    end_z: np.ndarray
    coefficient_r: np.ndarray
    coefficient_z: np.ndarray


def cell_edges(polygons) -> CellEdges:
    """Return the unique edges of ``polygons`` and each cell's signed incidence."""
    index: dict[tuple, int] = {}
    start, end = [], []
    cells, edges, values_r, values_z = [], [], [], []
    for cell, polygon in enumerate(polygons):
        vertices = np.asarray(polygon, dtype=np.float64)
        if (
            np.sum(
                vertices[:, 0] * np.roll(vertices[:, 1], -1)
                - np.roll(vertices[:, 0], -1) * vertices[:, 1]
            )
            < 0.0
        ):
            vertices = vertices[::-1]
        ring = np.concatenate([vertices, vertices[:1]])
        for a, b in zip(ring[:-1], ring[1:]):
            step = b - a
            length = float(np.hypot(*step))
            if length == 0.0:
                continue
            outward = np.array([step[1], -step[0]]) / length
            first, second = tuple(np.round(a, 9)), tuple(np.round(b, 9))
            key = (first, second) if first <= second else (second, first)
            if key not in index:
                index[key] = len(start)
                start.append(key[0])
                end.append(key[1])
            cells.append(cell)
            edges.append(index[key])
            values_r.append(-outward[1])
            values_z.append(outward[0])
    count = len(polygons)
    coefficient_r = np.zeros((count, len(start)))
    coefficient_z = np.zeros((count, len(start)))
    coefficient_r[cells, edges] = values_r
    coefficient_z[cells, edges] = values_z
    return CellEdges(
        np.array(start, dtype=np.float64)[:, 0],
        np.array(start, dtype=np.float64)[:, 1],
        np.array(end, dtype=np.float64)[:, 0],
        np.array(end, dtype=np.float64)[:, 1],
        coefficient_r,
        coefficient_z,
    )


def cell_interaction(
    polygons,
    target_r: np.ndarray,
    target_z: np.ndarray,
    *,
    plan: TilePlan,
    batched: bool = False,
    precision: Precision | str = Precision.DOUBLE,
    reverse_normals: int | None = None,
) -> np.ndarray:
    """Return the cell interaction matrix ``G``, shape ``(2T, 2N)`` [T per A/m].

    Rows are ``[B_R(targets), B_Z(targets)]`` and columns ``[M_R(cells),
    M_Z(cells)]``. Each cell's columns are the signed sum of its edge sheets over
    the one edge set, so a shared edge contributes once with its net sheet.
    ``reverse_normals`` flips one cell's edge normals, which is the mutation the
    agreement check is required to fail against.
    """
    edges = cell_edges(polygons)
    target_r = np.ascontiguousarray(target_r, dtype=np.float64).reshape(-1)
    target_z = np.ascontiguousarray(target_z, dtype=np.float64).reshape(-1)
    radial, height = sheet_edge_field(
        target_r,
        target_z,
        edges.start_r,
        edges.start_z,
        edges.end_r,
        edges.end_z,
        plan=plan,
        batched=batched,
        precision=precision,
    )
    coefficient_r, coefficient_z = edges.coefficient_r, edges.coefficient_z
    if reverse_normals is not None:
        coefficient_r = coefficient_r.copy()
        coefficient_z = coefficient_z.copy()
        coefficient_r[reverse_normals] *= -1.0
        coefficient_z[reverse_normals] *= -1.0
    count = len(polygons)
    interaction = np.empty((2 * target_r.size, 2 * count))
    interaction[: target_r.size, :count] = radial @ coefficient_r.T
    interaction[target_r.size :, :count] = height @ coefficient_r.T
    interaction[: target_r.size, count:] = radial @ coefficient_z.T
    interaction[target_r.size :, count:] = height @ coefficient_z.T
    return interaction


def _galerkin_edge_geometry(polygons):
    """Split collinear overlaps so each mutual integral has one singularity type."""
    from scipy.sparse import csr_matrix
    import shapely

    edges = cell_edges(polygons)
    starts = np.column_stack((edges.start_r, edges.start_z))
    ends = np.column_stack((edges.end_r, edges.end_z))
    vertices = np.unique(np.concatenate((starts, ends)), axis=0)
    tree = shapely.STRtree(shapely.points(vertices))
    tolerance = 64 * np.finfo(float).eps * max(1.0, np.abs(vertices).max())
    atoms, index, rows, columns = [], {}, [], []
    for k, (a, b) in enumerate(zip(starts, ends, strict=True)):
        candidates = tree.query(
            shapely.LineString([a, b]), predicate="dwithin", distance=tolerance
        )
        step = b - a
        parameter = (vertices[candidates] - a) @ step / (step @ step)
        selected = candidates[(parameter >= -tolerance) & (parameter <= 1 + tolerance)]
        selected = selected[np.argsort((vertices[selected] - a) @ step)]
        for first, second in zip(selected[:-1], selected[1:]):
            key = tuple(sorted((int(first), int(second))))
            if key not in index:
                index[key] = len(atoms)
                atoms.append(vertices[list(key)])
            rows.append(k)
            columns.append(index[key])
    incidence = csr_matrix(
        (np.ones(len(rows)), (rows, columns)), shape=(len(starts), len(atoms))
    )
    coefficients = np.concatenate((edges.coefficient_r, edges.coefficient_z))
    coefficients = csr_matrix(coefficients) @ incidence
    return np.asarray(atoms), coefficients


@functools.lru_cache(maxsize=16)
def _mutual_edge_evaluator(order, kind, linear=False):
    """Compile a shared reciprocal quadrature, including logarithmic edge pairs."""
    import jax
    import jax.numpy as jnp
    from nova.biot.completeelliptic import complete_kind
    from nova.biot.greens import (
        MU0,
        _filament_elliptic_combinations,
        traced_filament_greens,
    )

    nodes, weights = np.polynomial.legendre.leggauss(order)
    x, y = np.meshgrid((nodes + 1) / 2, (nodes + 1) / 2, indexing="ij")
    weight = jnp.asarray(np.outer(weights, weights).reshape(-1) / 4)
    x, y = jnp.asarray(x.reshape(-1)), jnp.asarray(y.reshape(-1))

    def flux(r, z, sr, sz, gap=None):
        """Return the total loop flux of one source/target pair.

        Every pair of distinct points delegates to the owner in
        :mod:`nova.biot.greens`. A coincident pair folds its parameter square
        about the diagonal, where the graded nodes approach the shared point
        until the coordinate difference underflows to zero -- and the owner
        derives its own separation from those coordinates. That one pair type
        supplies the exact squared separation of the folded square instead.
        """
        inactive = (r == 0) | (sr == 0)
        if gap is None:
            # The modulus is degenerate on the axis, where the loop flux is zero.
            psi, _, _ = traced_filament_greens(
                jnp,
                jnp.where(inactive, 1.0, r),
                z,
                jnp.where(inactive, 1.0, sr),
                sz,
            )
            return jnp.where(inactive, 0.0, psi)
        dz = z - sz
        span = (r + sr) ** 2 + dz**2
        span = jnp.where(inactive, 1.0, span)
        gap = jnp.where(inactive, 1.0, gap)
        complement = gap / span
        first, second = complete_kind(complement, xp=jnp)
        _, value, _ = _filament_elliptic_combinations(
            jnp, 4 * r * sr / span, complement, first, second
        )
        return jnp.where(inactive, 0.0, MU0 * jnp.sqrt(span) * value)

    @jax.jit
    def evaluate(a, b, c, d):
        a, b, c, d = (value[:, None, :] for value in (a, b, c, d))

        def pair(t, u, gap=None):
            target = a + t[None, :, None] * (b - a)
            source = c + u[None, :, None] * (d - c)
            return flux(
                target[..., 0], target[..., 1], source[..., 0], source[..., 1], gap
            )

        def weighted(t, u, gap=None):
            value = pair(t, u, gap)
            if not linear:
                return value
            left = jnp.stack((jnp.ones_like(t), t), axis=-1)
            right = jnp.stack((jnp.ones_like(u), u), axis=-1)
            return (
                value[..., None, None]
                * left[None, :, :, None]
                * right[None, :, None, :]
            )

        if linear:
            if kind == "self":
                t, u = x**3, x**3 * (1 - y**3)
                gap = jnp.sum((b - a) ** 2, axis=-1) * (x**3 * y**3)[None, :] ** 2
                values = (weighted(t, u, gap) + weighted(u, t, gap)) * (
                    9 * x**5 * y**2
                )[None, :, None, None]
            elif kind == "adjacent":
                t, u = x**3, x**3 * y
                values = (weighted(t, u) + weighted(u, t)) * (3 * x**5)[
                    None, :, None, None
                ]
            else:
                values = weighted(x, y)
            return jnp.einsum("pqij,q->pij", values, weight)
        if kind == "self":
            # Fold the square about its diagonal; the graded distance resolves log|t-u|.
            t, u = x**3, x**3 * (1 - y**3)
            gap = jnp.sum((b - a) ** 2, axis=-1) * (x**3 * y**3)[None, :] ** 2
            values = 2 * pair(t, u, gap) * (9 * x**5 * y**2)[None, :]
        elif kind == "adjacent":
            # Both segments start at their common endpoint.
            # Two triangles cover the parameter square.
            t, u = x**3, x**3 * y
            values = (pair(t, u) + pair(u, t)) * (3 * x**5)[None, :]
        else:
            values = pair(x, y)
        return values @ weight

    return evaluate


def galerkin_cell_energy(polygons, *, plan: TilePlan, order: int = 24):
    """Return the reciprocal edge-pair energy matrix and the cell volumes.

    For total loop flux Phi=2*pi*r*A_phi, Green's theorem gives
    integral B dV = boundary integral Phi (dr,dz). A cell's sheet current is
    K ds = M_R dr + M_Z dz. Thus V G = C L C.T, where L is the symmetric
    double line integral of the filament mutual flux and C carries edge normals.
    Coincident and endpoint-adjacent pairs use graded Duffy quadrature; smooth
    distant pairs use Gauss quadrature. Each undirected pair is integrated once.
    Collinear partial overlaps are split before classifying the singular pairs.

    The returned product is the raw contraction, before its two triangle halves
    are averaged, so a caller can measure the reciprocity defect of the
    assembly itself rather than of the symmetrised matrix.
    """
    if not isinstance(order, int) or order < 4:
        raise ValueError("mutual quadrature order must be an integer at least four")
    atoms, coefficient = _galerkin_edge_geometry(polygons)
    starts, ends = atoms[:, 0], atoms[:, 1]
    lengths = np.linalg.norm(ends - starts, axis=1)
    centres = (starts + ends) / 2
    count = len(atoms)
    mutual = np.empty((count, count))
    block = max(1, plan.block * 8)
    for begin in range(0, count, 32):
        row_parts = [
            np.full(count - row, row, dtype=int)
            for row in range(begin, min(begin + 32, count))
        ]
        rows = np.concatenate(row_parts)
        columns = np.concatenate(
            [np.arange(row, count) for row in range(begin, min(begin + 32, count))]
        )
        a, b, c, d = starts[rows], ends[rows], starts[columns], ends[columns]
        same = rows == columns
        adjacent = np.zeros(len(rows), dtype=bool)
        for first, second in ((0, 0), (0, 1), (1, 0), (1, 1)):
            shared = (
                np.all(atoms[rows, first] == atoms[columns, second], axis=1) & ~same
            )
            adjacent |= shared
            if first:
                a[shared], b[shared] = b[shared].copy(), a[shared].copy()
            if second:
                c[shared], d[shared] = d[shared].copy(), c[shared].copy()
        near = np.linalg.norm(centres[rows] - centres[columns], axis=1) < 3 * (
            lengths[rows] + lengths[columns]
        )
        for kind, selected, nodes in (
            ("self", same, order),
            ("adjacent", adjacent, order),
            ("regular", near & ~same & ~adjacent, order),
            ("regular", ~near & ~same & ~adjacent, 8),
        ):
            indices = np.flatnonzero(selected)
            evaluator = _mutual_edge_evaluator(nodes, kind)
            for offset in range(0, len(indices), block):
                chosen = indices[offset : offset + block]
                padded = np.pad(chosen, (0, block - len(chosen)), mode="edge")
                value = np.asarray(
                    evaluator(a[padded], b[padded], c[padded], d[padded])
                )[: len(chosen)]
                value = value * lengths[rows[chosen]] * lengths[columns[chosen]]
                mutual[rows[chosen], columns[chosen]] = value
                mutual[columns[chosen], rows[chosen]] = value
    # Sparse incidence keeps contraction proportional to the cell boundary count.
    energy = np.asarray((coefficient @ mutual) @ coefficient.T)
    import shapely

    # Geometry centroids evaluate first moments without subtracting large
    # shoelace terms in thin cells far from the axis.
    bodies = [shapely.Polygon(polygon) for polygon in polygons]
    volumes = [2 * np.pi * body.area * body.centroid.x for body in bodies]
    volume = np.tile(volumes, 2)
    if not np.isfinite(energy).all() or np.any(volume <= 0):
        raise ValueError("nonfinite mutual interaction or nonpositive cell volume")
    return energy, volume


def galerkin_cell_interaction(polygons, *, plan: TilePlan, order: int = 24):
    """Return the volume-weighted cell-mean interaction matrix.

    This is :func:`galerkin_cell_energy` divided by the row cell volume, with the
    two triangle halves of the energy matrix averaged so a caller sees one
    reciprocal operator. Reciprocity is assembled once per cell pair, which
    avoids reduction-order skew between the halves.
    """
    energy, volume = galerkin_cell_energy(polygons, plan=plan, order=order)
    upper = np.triu(energy)
    energy = upper + np.triu(energy, 1).T
    return energy / volume[:, None]


def _fill_tile(plan: TilePlan, target_r, target_z, edge, weight, norm):
    """Return the tile's geometry grown to the configured full tile shape.

    A tile at the edge of the matrix holds fewer targets or sources than the
    configured tile. Growing it back -- by repeating the tile's first target and
    first section, whose duplicated results are discarded -- is what makes EVERY
    tile of a build one shape, and therefore one compilation. The repeated
    geometry is real geometry, so the pad cannot produce a non-finite value that
    would have to be masked.
    """
    n_target, n_source = target_r.size, norm.size
    if n_target > plan.target_tile or n_source > plan.source_tile:
        raise ValueError(
            f"tile ({n_target}, {n_source}) exceeds the configured shape "
            f"({plan.target_tile}, {plan.source_tile})"
        )
    rows = np.zeros(plan.target_tile, dtype=np.intp)
    rows[:n_target] = np.arange(n_target)
    columns = np.zeros(plan.source_tile, dtype=np.intp)
    columns[:n_source] = np.arange(n_source)
    return (
        np.ascontiguousarray(target_r, dtype=np.float64)[rows],
        np.ascontiguousarray(target_z, dtype=np.float64)[rows],
        np.ascontiguousarray(edge[:, :, columns]),
        np.ascontiguousarray(weight[:, columns]),
        np.ascontiguousarray(norm[columns]),
    )


def _fill_moment_tile(
    plan,
    target_r,
    target_z,
    edge,
    weight,
    norm,
    section_centre,
    expansion_centre,
    reflection_axis,
    reflection_partner,
):
    """Grow one exact-moment tile and its per-section metadata to fixed shape."""
    filled = _fill_tile(plan, target_r, target_z, edge, weight, norm)
    n_source = np.size(norm)
    columns = np.zeros(plan.source_tile, dtype=np.intp)
    columns[:n_source] = np.arange(n_source)
    return (
        *filled,
        np.ascontiguousarray(section_centre[:, columns]),
        np.ascontiguousarray(expansion_centre[:, columns]),
        np.ascontiguousarray(reflection_axis[columns]),
        np.ascontiguousarray(reflection_partner[:, columns]),
    )


def _fill_arc_tile(
    plan: TilePlan,
    target_r,
    target_z,
    target_phi,
    edge,
    weight,
    norm,
    start,
    end,
):
    """Return one finite-arc tile grown to the fixed target/source shape."""
    n_target, n_source = np.size(target_r), np.size(norm)
    if n_target > plan.target_tile or n_source > plan.source_tile:
        raise ValueError(
            f"tile ({n_target}, {n_source}) exceeds the configured shape "
            f"({plan.target_tile}, {plan.source_tile})"
        )
    rows = np.zeros(plan.target_tile, dtype=np.intp)
    rows[:n_target] = np.arange(n_target)
    columns = np.zeros(plan.source_tile, dtype=np.intp)
    columns[:n_source] = np.arange(n_source)
    return (
        np.ascontiguousarray(target_r, dtype=np.float64)[rows],
        np.ascontiguousarray(target_z, dtype=np.float64)[rows],
        np.ascontiguousarray(target_phi, dtype=np.float64)[rows],
        np.ascontiguousarray(edge[:, :, columns]),
        np.ascontiguousarray(weight[:, columns]),
        np.ascontiguousarray(norm[columns]),
        np.ascontiguousarray(start, dtype=np.float64)[columns],
        np.ascontiguousarray(end, dtype=np.float64)[columns],
    )


class TileEvaluator:
    """A compiled tile kernel with the same signature as :func:`tile_coupling`.

    Holds one traced kernel for one tile shape and reports how many times it has
    been compiled, so a build can assert the shapes really are constant -- a
    retrace per tile would turn the compile into a per-tile cost instead of a
    per-build one.

    It carries the tile shape and the two choices that produced it, so a caller
    handing a warm evaluator to :func:`assemble` can be told it built the wrong
    thing rather than silently getting a build it did not ask for.
    """

    def __init__(
        self,
        kernel,
        plan: TilePlan,
        *,
        batched: bool,
        name: str,
        geometry: str = "ring",
        components: tuple[str, ...] = COMPONENTS,
        devices: int = 1,
        precision: Precision = Precision.DOUBLE,
        edge_count: int | None = None,
        compilation: CompilationCacheConfiguration,
        pairwise: bool = False,
    ):
        self._kernel = kernel
        self.plan = plan
        self.batched = batched
        self.kernel = name
        self.geometry = geometry
        self.components = components
        self.devices = devices
        self.precision = precision
        self.edge_count = edge_count
        self.compilation_cache_configuration = compilation
        self.compilation_cache_receipt = compilation.receipt()
        self.dtype = np.float32 if precision is Precision.SINGLE else np.float64
        self._staged_shape = False
        self.pairwise = pairwise

    @property
    def compile_count(self) -> int:
        """Return the number of distinct shapes the kernel has been compiled for."""
        return max(self._kernel._cache_size(), int(self._staged_shape))

    def prepare(self, *geometry, synchronize: bool = False):
        """Pad a tile and transfer its fixed-shape geometry to the selected device.

        ``synchronize`` is useful to a benchmark that needs input transfer as its
        own stage. Normal evaluation leaves the transfer asynchronous so the
        runtime can overlap it with launch preparation.
        """
        import jax
        import jax.numpy as jnp

        plan = self.plan
        n_target = np.size(geometry[0])
        if self.pairwise:
            n_source = np.size(geometry[4])
            if n_source != n_target or not 0 < n_target <= plan.block:
                raise ValueError(
                    "paired geometry must have one source per target within the block"
                )
            index = np.zeros(plan.block, dtype=np.intp)
            index[:n_target] = np.arange(n_target)
            filled = (
                np.asarray(geometry[0])[index],
                np.asarray(geometry[1])[index],
                np.asarray(geometry[2])[:, :, index],
                np.asarray(geometry[3])[:, index],
                np.asarray(geometry[4])[index],
            )
            edge_count = np.shape(geometry[2])[0]
        elif self.geometry == "ring":
            n_source = np.size(geometry[4])
            edge_count = np.shape(geometry[2])[0]
            filled = (
                _fill_moment_tile(plan, *geometry)
                if self.kernel == "moments"
                else _fill_tile(plan, *geometry)
            )
        elif self.geometry == "sheet":
            n_source = np.size(geometry[2])
            edge_count = None
            filled = _fill_sheet_tile(plan, *geometry)
        else:
            n_source = np.size(geometry[5])
            edge_count = np.shape(geometry[3])[0]
            filled = _fill_arc_tile(plan, *geometry)
        if self.edge_count is not None and edge_count != self.edge_count:
            raise ValueError(
                f"evaluator was built for {self.edge_count} packed edges, "
                f"not {edge_count}"
            )
        dtype = jnp.float32 if self.precision is Precision.SINGLE else jnp.float64
        arrays = tuple(
            jnp.asarray(
                value,
                dtype=(jnp.int32 if self.kernel == "moments" and index == 8 else dtype),
            )
            for index, value in enumerate(filled)
        )
        if synchronize:
            jax.block_until_ready(arrays)
        return n_target, n_source, arrays

    def compile(self, prepared):
        """Lower and compile one prepared tile without launching the kernel."""
        if self.devices != 1 or not hasattr(self._kernel, "lower"):
            raise ValueError("staged compilation requires one local device")
        executable = self._kernel.lower(*prepared[2]).compile()
        self._staged_shape = True
        return executable

    def launch(self, prepared, executable=None):
        """Launch a prepared tile and return its device-resident component rows."""
        kernel = self._kernel if executable is None else executable
        return kernel(*prepared[2])

    def materialize(self, result, n_target: int, n_source: int):
        """Transfer device rows to host and restore component matrix shapes."""
        result = np.asarray(result)
        if self.pairwise:
            return tuple(result[:, :n_target])
        plan = self.plan
        if self.devices > 1:
            result = result.reshape(-1, len(self.components), plan.block)
        flat = result.transpose(1, 0, 2).reshape(len(self.components), -1)[
            :, : plan.target_tile * plan.source_tile
        ]
        tile = flat.reshape(len(self.components), plan.target_tile, plan.source_tile)
        return tuple(tile[:, :n_target, :n_source])

    def __call__(self, *geometry):
        """Return the component sub-matrices of one tile, each shape ``(T, S)``."""
        prepared = self.prepare(*geometry)
        result = self.launch(prepared)
        return self.materialize(result, prepared[0], prepared[1])


def compilation_cache(
    directory=None,
    *,
    min_compile_seconds: float | None = None,
    max_size_bytes: int = _CACHE_LIMIT,
) -> pathlib.Path | None:
    """Point JAX's persistent compilation cache at ``directory`` and return it.

    An executable is a pure function of the graph, the JAX and XLA versions and
    the device, so keeping one on disk between processes is a cache in the strict
    sense -- it cannot change an answer, only the time taken to reach it. That
    matters for the large packed elliptic graphs exposed to diagnostic callers,
    whose compile can dominate a small evaluation.

    The directory comes from ``NOVA_COMPILATION_CACHE`` when it is set, falls back
    to the user cache home, and is switched off entirely by setting that variable
    to ``off`` (or empty) -- which is what a measurement of the compile itself has
    to do. An explicit ``directory`` overrides all of it. A directory already
    configured on JAX -- through ``JAX_COMPILATION_CACHE_DIR``, or by an earlier
    call -- is left alone, so a caller's own choice wins over this default.

    Entries are evicted least-recently-used above :data:`_CACHE_LIMIT`, so the
    cache is bounded without anybody having to tend it. ``min_compile_seconds``
    sets the compile time below which an executable is not worth storing; JAX's
    own default of one second already excludes everything cheap.
    """
    import jax

    # The persistent cache is this route's only cache; XLA's per-fusion autotune
    # results would be written beside it, thousands of synchronous small files on
    # shared storage, re-decided the same way on the next process.  Disable them
    # wherever this route configures the cache.
    jax.config.update("jax_persistent_cache_enable_xla_caches", "none")

    configured = jax.config.jax_compilation_cache_dir
    if directory is None:
        if configured is not None:
            return pathlib.Path(configured)
        directory = os.environ.get("NOVA_COMPILATION_CACHE")
        if directory is not None and directory.strip().lower() in _CACHE_OFF:
            return None
        if directory is None:
            directory = (
                pathlib.Path(
                    os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")
                )
                / "nova"
                / "kernels"
            )
    directory = pathlib.Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(directory))
    jax.config.update("jax_compilation_cache_max_size", max_size_bytes)
    if min_compile_seconds is not None:
        jax.config.update(
            "jax_persistent_cache_min_compile_time_secs", min_compile_seconds
        )
    return directory


def production_compilation_cache_configuration() -> CompilationCacheConfiguration:
    """Return the explicit cache configuration used by every production evaluator.

    The cache-home convention selects only the filesystem parent.  The route's
    namespace, storage threshold and size ceiling are fixed configuration, and
    neither an existing JAX cache nor ``NOVA_COMPILATION_CACHE`` participates in
    the selection.
    """
    cache_home = pathlib.Path(
        os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")
    )
    return CompilationCacheConfiguration(
        directory=cache_home.joinpath(*_PRODUCTION_CACHE_NAMESPACE),
        minimum_compile_seconds=_PRODUCTION_MIN_COMPILE_SECONDS,
        maximum_bytes=_CACHE_LIMIT,
    )


def configure_production_compilation_cache() -> CompilationCacheConfiguration:
    """Apply and return the production route's explicit persistent-cache policy."""
    configuration = production_compilation_cache_configuration()
    resolved = compilation_cache(
        configuration.resolved_directory,
        min_compile_seconds=configuration.minimum_compile_seconds,
        max_size_bytes=configuration.maximum_bytes,
    )
    if resolved != configuration.resolved_directory:
        raise RuntimeError("production compilation cache did not resolve as configured")
    return configuration


def tile_evaluator(
    plan: TilePlan,
    *,
    batched: bool = False,
    kernel: str = "quadrature",
    geometry: str = "ring",
    devices: int = 1,
    precision: Precision | str = Precision.AUTOMATIC,
    edge_count: int | None = None,
    flux_only: bool = False,
    pairwise: bool = False,
) -> TileEvaluator:
    """Return a compiled evaluator for the tiles of one plan.

    The evaluator is MEMOISED on its plan, mapping, kernel, geometry family,
    device count, resolved precision, and packed edge count: asking twice for the
    same tile shape returns the same object, and therefore the same executable.
    That turns compilation into a per-process cost rather than a per-build one:
    section coordinates are arguments to the kernel, not constants, so moving a
    section cannot force a retrace. :func:`forget_evaluators` releases them;
    :func:`compilation_cache`, which this enables unless the environment says
    otherwise, carries the executable across a process boundary as well.

    ``kernel`` chooses what a tile is evaluated WITH. ``"quadrature"`` traces the
    fixed-node phi rule the operator is validated against. ``"closed"`` traces the
    closed-form reduction of :func:`nova.biot.polygonanalytic.packed_analytic_greens`
    instead. The packed arithmetic is traceable because its elliptic integrals use
    fixed-trip descents and its dead lanes are held before evaluation. It remains a
    three-row closed reduction. ``"moments"`` is the product exact-section route:
    it carries the three uniform rows and their six first-moment companions through
    one fixed-shape unpaired trace. Finite product arcs stay on the host.

    ``batched`` chooses how the quadrature blocks are combined: ``False`` walks
    them with ``scan``, holding one block's temporaries live; ``True`` maps them
    with ``vmap``, presenting the whole tile as one batched kernel. Both come
    from the same trace and must agree with numpy, and measured on both a CPU
    and a GPU the batched form is the faster of the two -- the sequential scan
    denies the compiler the parallelism it would otherwise find across blocks.

    A batched tile does NOT respect :attr:`TilePlan.peak_bytes`: that is a model
    of one block's working set, and mapping the blocks makes the whole tile's
    quadrature live at once. Measured at the 16x48 rule on an H200, the device
    high-water mark ran 0.2-0.6 MB per pair in the tile, growing sub-linearly in
    the tile (131 MB at 400 pairs, 864 MB at 1600, 1.4 GB at 6400) because the
    compiler reuses buffers the model knows nothing about. Size a batched tile
    from a measurement -- ``benchmarks/tiled_backend.py`` reports the device
    high-water mark per run -- not from the configured byte budget.

    The pair list of a full tile is a constant of the plan, so it is closed over
    rather than passed: the compiled kernel is a function of geometry alone.
    ``precision="auto"`` resolves to float64 because that is the operator's
    validated numerical contract.  Explicit float32 builds a separate cached
    executable for callers whose accuracy budget licenses it.

    ``geometry="arc"`` selects the five-row diagnostic finite-arc driver. Its only
    kernel is ``"closed"``. ``devices`` divides pair blocks evenly across local
    devices with replicated geometry; multiple devices require ``batched``
    evaluation because the shard unit is the mapped block axis.

    ``flux_only`` emits only the flux row, allowing unused field arithmetic to
    be eliminated from the same owner. ``pairwise`` accepts one source per
    target instead of their Cartesian product and pads to ``plan.block``. This
    lets geometry-dependent near/far buckets reuse the fixed-shape tile kernel.
    Both choices are part of the warm evaluator identity and support the uniform
    ring kernels on one device.

    ``edge_count`` is part of the executable identity because the edge loop is a
    static traced bound. Product and assembly adapters always supply it; direct
    diagnostic callers may omit it when they intentionally allow shape-driven JAX
    compilation and inspect :attr:`TileEvaluator.compile_count` themselves.
    """
    if (flux_only or pairwise) and (
        geometry != "ring" or kernel == "moments" or devices != 1
    ):
        raise ValueError(
            "paired and flux-only tiles require a single-device uniform ring kernel"
        )
    compilation = configure_production_compilation_cache()
    if geometry not in {"ring", "arc"}:
        raise ValueError(f"unknown geometry {geometry!r}")
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}, not one of {KERNELS}")
    if geometry == "arc" and kernel != "closed":
        raise ValueError("finite arcs have only the closed packed kernel")
    if devices < 1:
        raise ValueError("devices must be positive")
    if devices > 1 and not batched:
        raise ValueError("multiple devices require batched block evaluation")
    if edge_count is not None and edge_count < 1:
        raise ValueError("packed edge count must be positive")
    resolved = resolve_precision(precision, Precision.DOUBLE)
    if geometry == "arc":
        return _warm_arc_evaluator(
            plan, batched, kernel, devices, resolved, edge_count, compilation
        )
    return _warm_evaluator(
        plan,
        batched,
        kernel,
        devices,
        resolved,
        edge_count,
        compilation,
        flux_only,
        pairwise,
    )


def forget_evaluators() -> None:
    """Drop every warm tile kernel, releasing its executable and its buffers.

    The next :func:`tile_evaluator` for a forgotten plan compiles again -- which
    is the point when a measurement of the compile is what is wanted, and the
    escape hatch when a long-lived process would rather have the device memory.
    """
    _warm_evaluator.cache_clear()
    _warm_arc_evaluator.cache_clear()
    _warm_sheet_evaluator.cache_clear()
    _polygon_current_evaluator.cache_clear()


@functools.lru_cache(maxsize=_WARM_EVALUATORS)
def _warm_evaluator(
    plan: TilePlan,
    batched: bool,
    kernel: str,
    devices: int,
    precision: Precision,
    edge_count: int | None,
    compilation: CompilationCacheConfiguration,
    flux_only: bool = False,
    pairwise: bool = False,
) -> TileEvaluator:
    """Trace and compile one tile kernel; see :func:`tile_evaluator`."""
    import jax
    import jax.numpy as jnp

    dtype = jnp.float32 if precision is Precision.SINGLE else jnp.float64

    phi, wts = _phi_rule(plan.n_panels, plan.n_nodes)
    cosp, sinp = np.cos(phi), np.sin(phi)
    sin2p, w_cos = np.sin(2.0 * phi), wts * cosp
    nodes = tuple(
        jnp.asarray(array, dtype=dtype) for array in (cosp, sinp, sin2p, w_cos)
    )
    if pairwise:
        rows = columns = np.arange(plan.block)
    else:
        rows, columns = _device_blocks(plan, devices)
    index = (jnp.asarray(rows), jnp.asarray(columns))
    two_pi = jnp.asarray(2.0 * np.pi, dtype=dtype)

    def one_block(target_r, target_z, edge, weight, norm, rows, columns):
        """Return the (3, block) components of one padded block of pairs."""
        r = jnp.take(target_r, rows)[:, None]
        z = jnp.take(target_z, rows)[:, None]
        psi, dpsi_dr, dpsi_dz = _traced_psi_gradient(
            jnp,
            r,
            z,
            jnp.take(edge, columns, axis=2)[..., None],
            jnp.take(weight, columns, axis=1),
            *nodes,
            jnp.take(norm, columns),
        )
        if flux_only:
            return psi[None]
        two_pi_r = two_pi * r[:, 0]
        return jnp.stack([psi, -dpsi_dz / two_pi_r, dpsi_dr / two_pi_r])

    def one_closed_block(target_r, target_z, edge, weight, norm, rows, columns):
        """Return the same (3, block) from the closed-form reduction instead.

        The closed form yields all three components directly, so unlike the
        quadrature there is no flux gradient to divide by ``2 pi r`` -- which is also
        why it stays finite on the axis.
        """
        values = packed_analytic_greens(
            jnp,
            jnp.take(target_r, rows),
            jnp.take(target_z, rows),
            jnp.take(edge, columns, axis=2),
            jnp.take(weight, columns, axis=1),
            jnp.take(norm, columns),
        )
        return jnp.stack(values[:1] if flux_only else values)

    def one_moment_block(
        target_r,
        target_z,
        edge,
        weight,
        norm,
        section_centre,
        expansion_centre,
        reflection_axis,
        reflection_partner,
        rows,
        columns,
    ):
        """Return all nine exact finite-section rows for one pair block."""
        return jnp.stack(
            packed_analytic_moments(
                jnp,
                jnp.take(target_r, rows),
                jnp.take(target_z, rows),
                jnp.take(edge, columns, axis=2),
                jnp.take(weight, columns, axis=1),
                jnp.take(norm, columns),
                jnp.take(section_centre, columns, axis=1),
                jnp.take(expansion_centre, columns, axis=1),
                jnp.take(reflection_axis, columns),
                jnp.take(reflection_partner, columns, axis=1),
            )
        )

    evaluate_block = {
        "quadrature": one_block,
        "closed": one_closed_block,
        "moments": one_moment_block,
    }[kernel]

    def over_blocks(*arguments):
        """Evaluate every block of the tile, mapped or walked."""
        geometry = arguments[:-2]
        rows, columns = arguments[-2:]
        if batched:
            return jax.vmap(evaluate_block, in_axes=(None,) * len(geometry) + (0, 0))(
                *geometry, rows, columns
            )

        def step(carry, block):
            return carry, evaluate_block(*geometry, *block)

        return jax.lax.scan(step, None, (rows, columns))[1]

    if pairwise:
        compiled = jax.jit(lambda *geometry: evaluate_block(*geometry, *index))
    elif devices == 1:
        compiled = jax.jit(lambda *geometry: over_blocks(*geometry, *index))
    else:
        available = jax.local_devices()
        if devices > len(available):
            raise ValueError(
                f"asked for {devices} devices, only {len(available)} are visible"
            )
        compiled = jax.pmap(
            over_blocks,
            in_axes=(None,) * (9 if kernel == "moments" else 5) + (0, 0),
            devices=available[:devices],
        )
        mapped_kernel = compiled
        seen = [False]

        def mapped(*geometry):
            result = mapped_kernel(*geometry, *index)
            seen[0] = True
            return result

        mapped._cache_size = lambda: int(seen[0])
        compiled = mapped
    return TileEvaluator(
        compiled,
        plan,
        batched=batched,
        name=kernel,
        devices=devices,
        precision=precision,
        edge_count=edge_count,
        components=MOMENT_COMPONENTS
        if kernel == "moments"
        else (("Psi",) if flux_only else COMPONENTS),
        compilation=compilation,
        pairwise=pairwise,
    )


@functools.lru_cache(maxsize=_WARM_EVALUATORS)
def _warm_arc_evaluator(
    plan: TilePlan,
    batched: bool,
    kernel: str,
    devices: int,
    precision: Precision,
    edge_count: int | None,
    compilation: CompilationCacheConfiguration,
) -> TileEvaluator:
    """Trace and compile the finite-arc packed kernel for one tile shape."""
    import jax
    import jax.numpy as jnp

    rows, columns = _device_blocks(plan, devices)
    index = (jnp.asarray(rows), jnp.asarray(columns))

    def one_block(
        target_r,
        target_z,
        target_phi,
        edge,
        weight,
        norm,
        start,
        end,
        rows,
        columns,
    ):
        """Return the five finite-arc components of one padded pair block."""
        return jnp.stack(
            packed_arc_greens(
                jnp,
                jnp.take(target_r, rows),
                jnp.take(target_z, rows),
                jnp.take(target_phi, rows),
                jnp.take(edge, columns, axis=2),
                jnp.take(weight, columns, axis=1),
                jnp.take(norm, columns),
                jnp.take(start, columns),
                jnp.take(end, columns),
            )
        )

    def over_blocks(
        target_r,
        target_z,
        target_phi,
        edge,
        weight,
        norm,
        start,
        end,
        rows,
        columns,
    ):
        """Evaluate every finite-arc block of the tile, mapped or walked."""
        geometry = (
            target_r,
            target_z,
            target_phi,
            edge,
            weight,
            norm,
            start,
            end,
        )
        if batched:
            return jax.vmap(one_block, in_axes=(None,) * 8 + (0, 0))(
                *geometry, rows, columns
            )

        def step(carry, block):
            return carry, one_block(*geometry, *block)

        return jax.lax.scan(step, None, (rows, columns))[1]

    if devices == 1:
        compiled = jax.jit(lambda *geometry: over_blocks(*geometry, *index))
    else:
        available = jax.local_devices()
        if devices > len(available):
            raise ValueError(
                f"asked for {devices} devices, only {len(available)} are visible"
            )
        compiled = jax.pmap(
            over_blocks,
            in_axes=(None,) * 8 + (0, 0),
            devices=available[:devices],
        )
        mapped_kernel = compiled
        seen = [False]

        def mapped(*geometry):
            result = mapped_kernel(*geometry, *index)
            seen[0] = True
            return result

        mapped._cache_size = lambda: int(seen[0])
        compiled = mapped
    return TileEvaluator(
        compiled,
        plan,
        batched=batched,
        name=kernel,
        geometry="arc",
        components=ARC_COMPONENTS,
        devices=devices,
        precision=precision,
        edge_count=edge_count,
        compilation=compilation,
    )


_CONTEXT: dict = {}


def _open_worker(path, target_r, target_z, edge, weight, norm, plan):
    """Attach a pool worker to the store and the shared geometry."""
    _CONTEXT.update(
        store=zarr.open_group(path, mode="r+"),
        target_r=target_r,
        target_z=target_z,
        edge=edge,
        weight=weight,
        norm=norm,
        plan=plan,
    )


def _write_tile(bounds):
    """Evaluate one tile and write it into its own chunk of the store."""
    rows, columns = bounds
    plan: TilePlan = _CONTEXT["plan"]
    result = tile_coupling(
        _CONTEXT["target_r"][rows],
        _CONTEXT["target_z"][rows],
        _CONTEXT["edge"][:, :, columns],
        _CONTEXT["weight"][:, columns],
        _CONTEXT["norm"][columns],
        n_panels=plan.n_panels,
        n_nodes=plan.n_nodes,
        block=plan.block,
    )
    for name, block in zip(COMPONENTS, result):
        _CONTEXT["store"][name][rows, columns] = block
    return (rows.start, columns.start)


#: A batched tile does not respect :attr:`TilePlan.peak_bytes` -- mapping the
#: quadrature blocks makes the whole tile live at once -- so its shape is taken
#: from the measured high-water curve above rather than from a byte budget.
#: 64 x 64 is 4096 pairs, about a gigabyte at the 16x48 rule.
SECTION_BLOCK_TILE = 64


def section_component_block(
    target_r: np.ndarray,
    target_z: np.ndarray,
    sections: list[np.ndarray],
    *,
    components: tuple[str, ...] = COMPONENTS,
    tile_target: int = SECTION_BLOCK_TILE,
    tile_source: int = SECTION_BLOCK_TILE,
    precision: Precision | str = Precision.DOUBLE,
) -> tuple[dict[str, np.ndarray], int]:
    """Return per-ampere field blocks for every (target, section) pair.

    :func:`assemble` streams a whole operator to a store, which is the right
    shape for a build too large to hold. A response matrix over a few thousand
    targets and a few hundred sections is not, and the caller wants the block
    itself: this returns one ``(target, section)`` matrix per requested
    component through the same traced kernel, one compile for the build.

    It exists so a response build stops calling
    :func:`nova.biot.polygon.polygon_greens` once per section. That host kernel
    is a Python loop over target blocks with in-place assignment; it cannot take
    a traced array and cannot reach a device. Measured on one P100 over 938
    sections and 1126 targets, this path is 369 times the host kernel on the
    steady launch and 221 times once its single compile is paid, agreeing to
    1.7e-16 absolute against a peak element of 1.0e-05.

    A single launch returns every component, so asking for the radial and
    vertical blocks beside the flux costs one kernel evaluation rather than
    three; ``kernel_evaluations`` counts the launches actually made.
    """
    import jax

    from nova.biot.polygon import pad_batch

    requested = tuple(components)
    unknown = [name for name in requested if name not in COMPONENTS]
    if unknown:
        raise ValueError(f"unknown field components {unknown}, not in {COMPONENTS}")
    edge, weight, norm = pad_batch(sections)
    n_target = int(np.size(target_r))
    n_source = len(sections)
    target_tile = min(int(tile_target), n_target)
    source_tile = min(int(tile_source), n_source)
    plan = TilePlan(
        target_tile=target_tile,
        source_tile=source_tile,
        block=target_tile * source_tile,
        n_panels=16,
        n_nodes=48,
    )
    evaluator = tile_evaluator(
        plan,
        batched=True,
        kernel="quadrature",
        precision=precision,
        edge_count=int(edge.shape[0]),
    )
    radial = np.ascontiguousarray(np.asarray(target_r, dtype=np.float64).reshape(-1))
    vertical = np.ascontiguousarray(np.asarray(target_z, dtype=np.float64).reshape(-1))
    blocks = {
        name: np.empty((n_target, n_source), dtype=np.float64) for name in requested
    }
    executable = None
    kernel_evaluations = 0
    for target_slice, source_slice in plan.tiles(n_target, n_source):
        prepared = evaluator.prepare(
            radial[target_slice],
            vertical[target_slice],
            edge[..., source_slice],
            weight[:, source_slice],
            norm[source_slice],
        )
        if executable is None:
            executable = evaluator.compile(prepared)
        rows = evaluator.launch(prepared, executable)
        kernel_evaluations += 1
        jax.block_until_ready(rows)
        materialized = evaluator.materialize(
            rows,
            target_slice.stop - target_slice.start,
            source_slice.stop - source_slice.start,
        )
        for name in requested:
            blocks[name][target_slice, source_slice] = materialized[
                COMPONENTS.index(name)
            ]
    return blocks, kernel_evaluations


def section_flux_block(
    target_r: np.ndarray,
    target_z: np.ndarray,
    sections: list[np.ndarray],
    *,
    tile_target: int = SECTION_BLOCK_TILE,
    tile_source: int = SECTION_BLOCK_TILE,
    precision: Precision | str = Precision.DOUBLE,
) -> np.ndarray:
    """Return per-ampere flux for every (target, section) pair, in memory."""
    blocks, _evaluations = section_component_block(
        target_r,
        target_z,
        sections,
        components=("Psi",),
        tile_target=tile_target,
        tile_source=tile_source,
        precision=precision,
    )
    return blocks["Psi"]


def assemble(
    path,
    target_r: np.ndarray,
    target_z: np.ndarray,
    sections: list[np.ndarray],
    *,
    plan: TilePlan,
    workers: int = 1,
    backend: str = "numpy",
    batched: bool = False,
    kernel: str = "quadrature",
    evaluator: TileEvaluator | None = None,
    devices: int = 1,
    precision: Precision | str = Precision.AUTOMATIC,
) -> TilePlan:
    """Build the coupling operator tile by tile, streaming it into a zarr store.

    ``path`` is created (or overwritten) as a zarr group holding one array per
    component, chunked to the tile so that each tile write lands in exactly one
    chunk and no two workers touch the same chunk. Returns the plan actually
    used. Peak resident memory is one tile per worker, independent of the
    operator's total size.

    ``backend`` selects the tile evaluator: ``"numpy"`` spreads the tiles over
    ``workers`` processes, ``"jax"`` hands each tile to one compiled kernel in
    this process -- the device is the parallelism there, so a pool would only
    contend for it and ``workers`` must stay at one.  ``kernel`` selects what a
    tile is evaluated with; see :func:`tile_evaluator`.  Only the traced backend
    carries the closed form, the host route to it being
    :func:`nova.biot.polygonanalytic.polygon_analytic_greens` with its own
    value-dependent shortcuts.

    ``evaluator`` supplies an already-compiled kernel instead of asking for one.
    It is rarely needed -- :func:`tile_evaluator` memoises, so successive builds
    of the same tile shape share an executable whether or not it is passed -- and
    exists for a caller holding an evaluator it built itself. It must have been
    built for this plan, kernel and mapping; anything else is refused rather than
    quietly building something other than what was asked for.
    """
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}, not one of {KERNELS}")
    if evaluator is not None:
        if backend != "jax":
            raise ValueError(f"the {backend!r} backend takes no compiled evaluator")
        resolved = resolve_precision(precision, Precision.DOUBLE)
        asked = (plan, kernel, batched, "ring", devices, resolved)
        built = (
            evaluator.plan,
            evaluator.kernel,
            evaluator.batched,
            evaluator.geometry,
            evaluator.devices,
            evaluator.precision,
        )
        if asked != built:
            raise ValueError(f"evaluator built for {built}, not the requested {asked}")
    target_r = np.ascontiguousarray(target_r, dtype=np.float64)
    target_z = np.ascontiguousarray(target_z, dtype=np.float64)
    edge, weight, norm = pad_batch(sections)
    if evaluator is not None and evaluator.edge_count not in (None, edge.shape[0]):
        raise ValueError(
            f"evaluator was built for {evaluator.edge_count} packed edges, "
            f"not {edge.shape[0]}"
        )
    shape = (target_r.size, len(sections))

    store = zarr.open_group(str(path), mode="w")
    for name in COMPONENTS:
        store.create_array(
            name,
            shape=shape,
            chunks=(plan.target_tile, plan.source_tile),
            dtype="float64",
        )
    bounds = list(plan.tiles(*shape))
    if backend == "jax":
        if workers > 1:
            raise ValueError("the jax backend evaluates tiles in one process")
        evaluate = evaluator
        if evaluate is None:
            evaluate = tile_evaluator(
                plan,
                batched=batched,
                kernel=kernel,
                devices=devices,
                precision=precision,
                edge_count=edge.shape[0],
            )
        for rows, columns in bounds:
            tile = evaluate(
                target_r[rows],
                target_z[rows],
                edge[:, :, columns],
                weight[:, columns],
                norm[columns],
            )
            for name, component in zip(COMPONENTS, tile):
                store[name][rows, columns] = component
        return plan
    if backend != "numpy":
        raise ValueError(f"unknown backend {backend!r}")
    if kernel != "quadrature":
        raise ValueError(f"the numpy backend has no {kernel!r} kernel")
    if workers <= 1:
        _open_worker(str(path), target_r, target_z, edge, weight, norm, plan)
        for tile in bounds:
            _write_tile(tile)
        return plan
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_open_worker,
        initargs=(str(path), target_r, target_z, edge, weight, norm, plan),
    ) as pool:
        list(pool.map(_write_tile, bounds, chunksize=1))
    return plan


def assemble_arcs(
    path,
    target_r: np.ndarray,
    target_z: np.ndarray,
    target_phi: np.ndarray,
    sections: list[np.ndarray],
    start: np.ndarray,
    end: np.ndarray,
    *,
    plan: TilePlan,
    batched: bool = True,
    evaluator: TileEvaluator | None = None,
    devices: int = 1,
    precision: Precision | str = Precision.AUTOMATIC,
) -> TilePlan:
    """Build a diagnostic finite-arc operator with the packed closed kernel.

    Targets are cylindrical ``(r, z, phi)`` arrays and each section has one
    ``start``/``end`` azimuth.  The result is streamed into five zarr arrays,
    chunked to ``plan``.  Blocks are mapped within each accelerator; with
    ``devices > 1`` they are divided evenly across visible devices by ``pmap``.
    Geometry is replicated because it is small relative to the pair-space
    temporaries and output that are sharded. Product finite arcs use their host
    route; this entry point exists for parity, differentiation and resource study.
    """
    target_r = np.ascontiguousarray(target_r, dtype=np.float64)
    target_z = np.ascontiguousarray(target_z, dtype=np.float64)
    target_phi = np.ascontiguousarray(target_phi, dtype=np.float64)
    start = np.ascontiguousarray(start, dtype=np.float64)
    end = np.ascontiguousarray(end, dtype=np.float64)
    if not (target_r.shape == target_z.shape == target_phi.shape):
        raise ValueError("target r, z and phi arrays must have the same shape")
    if not (len(sections) == start.size == end.size):
        raise ValueError("each finite-arc section needs one start and end")
    edge, weight, norm = pad_batch(sections)
    shape = (target_r.size, len(sections))

    if evaluator is None:
        evaluator = tile_evaluator(
            plan,
            batched=batched,
            kernel="closed",
            geometry="arc",
            devices=devices,
            precision=precision,
            edge_count=edge.shape[0],
        )
    elif evaluator.edge_count not in (None, edge.shape[0]):
        raise ValueError(
            f"evaluator was built for {evaluator.edge_count} packed edges, "
            f"not {edge.shape[0]}"
        )
    resolved = resolve_precision(precision, Precision.DOUBLE)
    asked = (plan, "closed", batched, "arc", devices, resolved)
    built = (
        evaluator.plan,
        evaluator.kernel,
        evaluator.batched,
        evaluator.geometry,
        evaluator.devices,
        evaluator.precision,
    )
    if asked != built:
        raise ValueError(f"evaluator built for {built}, not the requested {asked}")

    store = zarr.open_group(str(path), mode="w")
    for name in ARC_COMPONENTS:
        store.create_array(
            name,
            shape=shape,
            chunks=(plan.target_tile, plan.source_tile),
            dtype="float64",
        )
    for rows, columns in plan.tiles(*shape):
        tile = evaluator(
            target_r[rows],
            target_z[rows],
            target_phi[rows],
            edge[:, :, columns],
            weight[:, columns],
            norm[columns],
            start[columns],
            end[columns],
        )
        for name, component in zip(ARC_COMPONENTS, tile):
            store[name][rows, columns] = component
    return plan


def budget_from_environment(default: int = 512 << 20) -> int:
    """Return a per-worker byte budget, divided across the visible cores.

    A build should not have to be told how much memory it may use. Where the
    process is confined -- a SLURM allocation, a container -- that confinement
    is the honest answer; otherwise fall back to ``default``.
    """
    limit = os.environ.get("SLURM_MEM_PER_NODE")
    if limit is not None:
        return int(limit) << 20
    return default


__all__ = [
    "ARC_COMPONENTS",
    "CompilationCacheConfiguration",
    "KERNELS",
    "MOMENT_COMPONENTS",
    "TileEvaluator",
    "TilePlan",
    "CellEdges",
    "SHEET_COMPONENTS",
    "assemble",
    "assemble_arcs",
    "budget_from_environment",
    "cell_edges",
    "cell_interaction",
    "compilation_cache",
    "configure_production_compilation_cache",
    "forget_evaluators",
    "linear_magnetisation_geometry",
    "linear_galerkin_cell_interaction",
    "linear_cell_interaction",
    "packed_sheet_end_scale",
    "packed_sheet_field",
    "plan_tiles",
    "production_compilation_cache_configuration",
    "sheet_edge_field",
    "tile_coupling",
    "tile_evaluator",
]


def linear_magnetisation_geometry(polygons):
    """Return scaled linear basis, Gram blocks and bound-current incidence.

    Basis order is (component, cell, [constant, radial, vertical]). The two
    gradients are scaled by the square root of the cell area for conditioning.
    Edge current density is affine in the edge parameter; volume current is
    dM_R/dz - dM_Z/dr. All coefficients refer to the authored poloidal geometry.
    """
    from scipy.sparse import coo_matrix
    import shapely
    from nova.biot.sectionaverage import section_nodes

    bodies = [shapely.Polygon(p) for p in polygons]
    centres = np.asarray([[p.centroid.x, p.centroid.y] for p in bodies])
    scale = np.sqrt([p.area for p in bodies])
    count = len(polygons)
    atoms, normals = _galerkin_edge_geometry(polygons)
    rows, columns, values = [], [], []
    for row, edge, normal in zip(
        normals.tocoo().row, normals.tocoo().col, normals.tocoo().data, strict=True
    ):
        cell = row % count
        delta = (atoms[edge] - centres[cell]) / scale[cell]
        density = (
            np.array(
                [
                    [1.0, 0.0],
                    [delta[0, 0], delta[1, 0] - delta[0, 0]],
                    [delta[0, 1], delta[1, 1] - delta[0, 1]],
                ]
            )
            * normal
        )
        for basis in range(3):
            for power in range(2):
                rows.append(3 * row + basis)
                columns.append(2 * edge + power)
                values.append(density[basis, power])
    edge_coefficient = coo_matrix(
        (values, (rows, columns)), shape=(6 * count, 2 * len(atoms))
    ).tocsr()
    volume_coefficient = coo_matrix(
        (
            np.r_[1 / scale, -1 / scale],
            (
                np.r_[3 * np.arange(count) + 2, 3 * (count + np.arange(count)) + 1],
                np.tile(np.arange(count), 2),
            ),
        ),
        shape=(6 * count, count),
    ).tocsr()
    blocks, points, weights, basis_values, owners = [], [], [], [], []
    for cell, polygon in enumerate(polygons):
        point, weight = section_nodes(polygon, 6)
        basis = np.column_stack(
            (np.ones(len(point)), (point - centres[cell]) / scale[cell])
        )
        volume_weight = 2 * np.pi * point[:, 0] * weight
        blocks.append(basis.T @ (volume_weight[:, None] * basis))
        points.append(point)
        weights.append(volume_weight)
        basis_values.append(basis)
        owners.extend([cell] * len(point))
    return dict(
        atoms=atoms,
        edge_coefficient=edge_coefficient,
        volume_coefficient=volume_coefficient,
        centres=centres,
        scale=scale,
        gram=np.asarray(blocks),
        points=np.concatenate(points),
        weights=np.concatenate(weights),
        basis=np.concatenate(basis_values),
        owners=np.asarray(owners),
    )


def _segment_separation(start_a, end_a, start_b, end_b):
    """Return the smallest distance between two batches of atom segments.

    The four endpoint-to-segment distances bound the segment-segment distance
    from above and equal it wherever the segments do not cross, which is the
    case for every pair of boundary atoms in a valid mesh.  A crossing pair
    keeps the larger endpoint distance rather than zero, which only leaves that
    pair at the order it would have had anyway.
    """

    return np.minimum.reduce(
        (
            point_to_segment_distance(start_a, start_b, end_b),
            point_to_segment_distance(end_a, end_b, start_b),
            point_to_segment_distance(start_b, start_a, end_a),
            point_to_segment_distance(end_b, end_a, start_a),
        )
    )


# Node counts the near atom pairs are integrated at: the order itself, then a
# fixed ladder above it.  The counts are drawn from a ladder rather than
# computed per pair so the quadrature compiles once per rung.
_EDGE_ATOM_NODE_LADDER = (24, 32, 48, 64, 96, 128, 192, 256)

# Nodes the edge quadrature must place inside the span where two near atoms
# face each other across their separation.  The pair's mutual flux is a ridge
# of width equal to the separation along each atom, so a tensor Gauss rule of
# n nodes along an atom of length L resolves it once n * separation / L exceeds
# a few; below that the rule aliases the ridge and the assembled form gains
# energy it does not have.  Two is the measured floor: on a 9.375 x 152.4 mm
# strip (aspect 16.3) the delivered single rule at 24 nodes reads a quotient
# 1.4e-3 above the demagnetisation bound, and the rule below picks 48 and 96
# nodes on the elongated facing pairs and reads 2.0e-7 below it.  The ladder
# carries rungs to 256 nodes because the demand grows with the aspect: a
# 9.375 x 609.6 mm strip (aspect 65) needs about 130 nodes and reads above the
# bound when the ladder stops at 96.  The top rung is a ceiling: a pair whose
# span exceeds 128 separations keeps the 256-node rule, which is reported as the
# rule's measured limit rather than claimed as resolved.
_EDGE_ATOM_RESOLUTION = 2.0

# Raising a subset of near pairs is not monotone towards the bound.  The
# quotient follows how the quadrature error projects onto the mode that
# maximises energy, not how large the error is: on a 9.375 mm x 112.5 mm strip
# a rule raising 92 of 1409 near pairs to 32 nodes carries a smaller error form
# than the single 24-node rule (norm 5.19e-6 against 8.39e-6 in the bound's
# metric) and still reads 1.0000159 against 1.0000033, because its error at
# the mode each rule maximises is 1.86e-5 against 5.28e-6.  Both forms are
# exactly symmetric -- antisymmetric share 4e-17 -- so this is not a lost
# reciprocity between (i, j) and (j, i): a pair raised at a different order
# from its neighbours is integrated by a different rule than the couplings it
# enters, and that mixture is not the error of any single rule.


def _near_edge_nodes(order, span, separation, ladder=_EDGE_ATOM_NODE_LADDER):
    """Return the node count each near atom pair is integrated at.

    ``span`` is the longer atom of the pair and ``separation`` the distance
    between the two.  A pair whose atoms are compact relative to their
    separation is smooth at ``order`` and keeps it; a pair whose atoms span
    many separations takes the first ladder rung that places
    :data:`_EDGE_ATOM_RESOLUTION` nodes inside the facing span.  Zero
    separation is a coincident or crossing pair, whose singularity the callers
    handle through the Duffy classes, so a pair must be taken as it is.
    """
    rungs = np.array(sorted(set(ladder) | {order}), dtype=float)
    span = np.asarray(span, dtype=float)
    separation = np.asarray(separation, dtype=float)
    wanted = np.full(span.shape, float(order))
    elongated = separation > 0.0
    if np.any(elongated):
        wanted[elongated] = np.maximum(
            order,
            _EDGE_ATOM_RESOLUTION * span[elongated] / separation[elongated],
        )
    index = np.searchsorted(rungs, wanted, side="left")
    return rungs[np.clip(index, 0, len(rungs) - 1)]


def _linear_edge_mutual(atoms, plan, order):
    """Return reciprocal affine edge-current mutual flux, with Duffy diagonals."""
    count = len(atoms)
    lengths = np.linalg.norm(atoms[:, 1] - atoms[:, 0], axis=1)
    centres = atoms.mean(axis=1)
    mutual = np.empty((2 * count, 2 * count))
    tile = TilePlan(
        plan.target_tile,
        plan.source_tile,
        max(1024, plan.block),
        plan.n_panels,
        plan.n_nodes,
    )
    blocks = mutual.reshape(count, 2, count, 2)
    transform = np.array([[1.0, 1.0], [0.0, -1.0]])
    for target, source in tile.tiles(count, count):
        if source.stop <= target.start:
            continue
        rows = np.repeat(
            np.arange(target.start, target.stop), source.stop - source.start
        )
        columns = np.tile(
            np.arange(source.start, source.stop), target.stop - target.start
        )
        keep = columns >= rows
        rows, columns = rows[keep], columns[keep]
        a, b = atoms[rows, 0].copy(), atoms[rows, 1].copy()
        c, d = atoms[columns, 0].copy(), atoms[columns, 1].copy()
        same = rows == columns
        adjacent = np.zeros(len(rows), dtype=bool)
        flip_left = np.zeros(len(rows), dtype=bool)
        flip_right = np.zeros(len(rows), dtype=bool)
        for first, second in ((0, 0), (0, 1), (1, 0), (1, 1)):
            shared = (
                np.all(atoms[rows, first] == atoms[columns, second], axis=1) & ~same
            )
            adjacent |= shared
            flip_left |= shared & bool(first)
            flip_right |= shared & bool(second)
        a[flip_left], b[flip_left] = b[flip_left].copy(), a[flip_left].copy()
        c[flip_right], d[flip_right] = d[flip_right].copy(), c[flip_right].copy()
        near = np.linalg.norm(centres[rows] - centres[columns], axis=1) < 3 * (
            lengths[rows] + lengths[columns]
        )
        regular_near = near & ~same & ~adjacent
        node_count = np.full(len(rows), order)
        selected_near = np.flatnonzero(regular_near)
        if len(selected_near):
            node_count[selected_near] = _near_edge_nodes(
                order,
                np.maximum(
                    lengths[rows[selected_near]], lengths[columns[selected_near]]
                ),
                _segment_separation(
                    a[selected_near],
                    b[selected_near],
                    c[selected_near],
                    d[selected_near],
                ),
            )
        for kind, selected, nodes in (
            ("self", same, node_count),
            ("adjacent", adjacent, node_count),
            ("regular", regular_near, node_count),
            ("regular", ~near & ~same & ~adjacent, np.full(len(rows), 8)),
        ):
            for value in np.unique(nodes[selected]):
                indices = np.flatnonzero(selected & (nodes == value))
                evaluator = _mutual_edge_evaluator(int(value), kind, True)
                for offset in range(0, len(indices), tile.block):
                    chosen = indices[offset : offset + tile.block]
                    padded = np.pad(chosen, (0, tile.block - len(chosen)), mode="edge")
                    entry = np.array(
                        evaluator(a[padded], b[padded], c[padded], d[padded])
                    )[: len(chosen)]
                    entry[flip_left[chosen]] = transform.T @ entry[flip_left[chosen]]
                    entry[flip_right[chosen]] = entry[flip_right[chosen]] @ transform
                    entry *= (lengths[rows[chosen]] * lengths[columns[chosen]])[
                        :, None, None
                    ]
                    blocks[rows[chosen], :, columns[chosen], :] = entry
                    blocks[columns[chosen], :, rows[chosen], :] = entry.transpose(
                        0, 2, 1
                    )
    return mutual


def _polygon_current_geometry(polygons):
    """Pack triangle sources once, preserving their cell-current incidence."""
    from scipy.sparse import coo_matrix
    import shapely

    triangles, owners, areas = [], [], []
    for cell, polygon in enumerate(polygons):
        for triangle in shapely.get_parts(
            shapely.constrained_delaunay_triangles(shapely.Polygon(polygon))
        ):
            triangles.append(np.asarray(triangle.exterior.coords)[:-1])
            owners.append(cell)
            areas.append(triangle.area)
    edge, weight, norm = pad_batch(triangles, edge_count=3)
    incidence = coo_matrix(
        (areas, (np.arange(len(owners)), owners)), shape=(len(owners), len(polygons))
    ).tocsr()
    return edge, weight, norm, incidence


@functools.lru_cache(maxsize=8)
def _polygon_current_evaluator(flux_only, nodes, kernel="quadrature"):
    """Reuse the polygon tile owner for one fixed block of selected pairs."""
    block = 2048 if nodes == 192 else 8192
    return tile_evaluator(
        TilePlan(256, 256, block, 16, nodes),
        batched=True,
        kernel=kernel,
        edge_count=3,
        flux_only=flux_only,
        pairwise=True,
    )


def _polygon_current_response(
    polygons,
    points,
    plan,
    *,
    packed=None,
    flux_only=False,
    kernel="quadrature",
    columns=None,
):
    """Evaluate uniform volume currents through the polygon quadrature owner.

    Triangle decomposition holds the traced graph at three edges even for
    curved polygon boundaries with many authored vertices. Responses are per
    unit current density, so triangle areas multiply the per-ampere kernel.
    The angular rule integrates the section analytically before quadrature;
    it never samples the spatial filament singularity. Exact axis fields use
    the closed owner's finite axis reduction instead of a flux derivative.
    ``columns`` is an optional boolean mask over the source polygons: the
    returned last axis then holds the selected polygons in ascending order, and
    only those columns are evaluated.  The near-field section rule reads it to
    refine a single cell's quadrature against its near neighbours alone.
    """
    edge, weight, norm, incidence = packed or _polygon_current_geometry(polygons)
    from nova.biot.polygonanalytic import _packed_axis_vertical_field, _packed_topology

    tile = TilePlan(256, 256, plan.block, 16, 192)
    centres = np.mean(edge[:, :2], axis=0).T
    diameters = np.max(
        np.hypot(edge[:, 2] - edge[:, 0], edge[:, 3] - edge[:, 1]), axis=0
    )
    components = 1 if flux_only else 3
    mask = None
    keep = None
    if columns is not None:
        mask = np.asarray(columns, dtype=bool)
        if mask.shape != (len(polygons),):
            raise ValueError("columns must be a boolean mask over the polygons")
        owner = incidence.indices[incidence.indptr[:-1]]
        keep = mask[owner]
        polygon_columns = np.flatnonzero(mask)
        result = np.zeros((components, len(points), int(mask.sum())))
    else:
        result = np.zeros((components, len(points), len(polygons)))
    for target, source in tile.tiles(len(points), len(norm)):
        rows = np.arange(target.start, target.stop)
        tile_columns = np.arange(source.start, source.stop)
        if keep is not None:
            tile_columns = tile_columns[keep[tile_columns]]
            if not len(tile_columns):
                continue
        rr = np.repeat(rows, len(tile_columns))
        cc = np.tile(tile_columns, len(rows))
        axis = points[rows, 0] == 0
        near = np.linalg.norm(points[rr] - centres[cc], axis=1) < 4 * diameters[cc]
        value = np.empty((components, len(rr)))
        for selected, order, block in ((near, 192, 2048), (~near, 48, 8192)):
            indices = np.flatnonzero(selected)
            evaluator = _polygon_current_evaluator(flux_only, order, kernel)
            for begin in range(0, len(indices), block):
                chosen = indices[begin : begin + block]
                r, c = rr[chosen], cc[chosen]
                value[:, chosen] = np.asarray(
                    evaluator(
                        np.where(points[r, 0] == 0, 1.0, points[r, 0]),
                        points[r, 1],
                        edge[:, :, c],
                        weight[:, c],
                        norm[c],
                    )
                )[:, : len(chosen)]
        value = value.reshape(components, len(rows), len(tile_columns))
        if np.any(axis):
            value[:, axis] = 0.0
            if not flux_only:
                ar = np.repeat(rows[axis], len(tile_columns))
                ac = np.tile(tile_columns, int(axis.sum()))
                _, present, _, _ = _packed_topology(np, weight[:, ac])
                value[2, axis] = _packed_axis_vertical_field(
                    np, points[ar, 1], edge[:, :, ac], present, norm[ac]
                ).reshape(int(axis.sum()), len(tile_columns))
        selected = (
            incidence[source]
            if mask is None
            else incidence[source][keep[source]][:, polygon_columns]
        )
        for component in range(components):
            result[component, target] += value[component] @ selected
    return result


def _volume_section_order(order):
    """Return the section-rule order of the distant pairs' volume potential.

    The volume potential's target points are a quadrature of a self-term that is
    logarithmic at the cell's own boundary, so the rule controls whether the
    assembled form stays dissipative.  A quarter of the edge order, six nodes per
    triangle at the default order, is not converged where that self-term is
    near-singular; it reproduces the distant pairs to 1e-10 or better and holds
    the metric-weighted quotient below one there.  The near pairs are integrated
    at :func:`_volume_near_section_order` instead.

    A quarter of the edge order at the default edge order is six nodes, which is
    the delivered rule for distant pairs.
    """
    return max(6, order // 4)


def _volume_near_section_order(order):
    """Return the section-rule order the near-field volume quadrature uses.

    Twelve nodes per triangle at the default edge order: the first rule that
    resolves the logarithmic self-term far enough to keep every measured gate
    shell below the demagnetisation bound.
    """
    return max(12, order // 2)


# Separation, in units of the narrower cell's least width, within which a pair's
# volume potential is integrated at the refined section order.  Chosen from the
# six-against-twelve node measurement of the assembled block on the 115-cell
# graded 16/80 shell (receipts/nearfield3 job log, nearfield-graded-16-80.npz):
# the block's largest entry is 9.5e-12 and the change it takes from the refined
# rule is 2.9e-18, so this compares the change against a scale three hundred
# times larger than the delivered rule's whole error.  The worst pair left at the
# coarse rule changes by 3.1e-9 of that scale at one cell width, 8.6e-10 at two,
# 2.4e-10 at three, 8.7e-11 at four and six (the same pair, at a ratio between
# four and six), and 5.6e-12 at eight, which is the first factor that puts the
# pair three decades below the six-node rule's own 1e-6-scale error rather than
# on it.  It refines 4299 of the shell's 13225 pairs, 33 per cent, because the
# graded mesh's 6 x 40 mm band has many neighbours inside eight of its least
# width.  Three quarters of the block's total change is carried by pairs inside
# one cell width, so the criterion is choosing a neighbourhood and not a
# threshold that happens to work.
_VOLUME_NEAR_FACTOR = 8.0


def _volume_near_mask(polygons):
    """Return which volume-potential pairs are integrated at the refined order.

    The volume potential's target points are the cell's own section quadrature,
    so a pair is near-singular when the two cells lie within a small multiple of
    the narrower cell's least width: the cell's own pair (separation zero), its
    adjacent pairs (separation zero through a shared edge), and the pairs across
    a thin band, such as the 6 x 40 mm cells of the graded mesh.  Bounding-box
    separation is the cell distance for the axis-aligned mesh this assembles and
    an upper bound on it for a general polygon, which flags a few extra pairs
    rather than dropping a singular one.  The mask is symmetric, because entry
    (i, j) reads row i's quadrature and entry (j, i) reads row j's.
    """
    vertices = [np.asarray(polygon, dtype=float) for polygon in polygons]
    bounds = np.array(
        [
            [
                vertex[:, 0].min(),
                vertex[:, 1].min(),
                vertex[:, 0].max(),
                vertex[:, 1].max(),
            ]
            for vertex in vertices
        ]
    )
    x0, y0, x1, y1 = bounds.T
    gap = np.maximum(
        0.0,
        np.maximum(x0[:, None] - x1[None, :], x0[None, :] - x1[:, None]),
    )
    rise = np.maximum(
        0.0,
        np.maximum(y0[:, None] - y1[None, :], y0[None, :] - y1[:, None]),
    )
    separation = np.hypot(gap, rise)
    least = np.minimum(x1 - x0, y1 - y0)
    within = separation <= _VOLUME_NEAR_FACTOR * np.minimum(
        least[:, None], least[None, :]
    )
    return within | within.T


def volume_mutual(polygons, plan, *, packed=None, section_order=6, refine_order=None):
    """Return the section-quadrature volume potential of every cell pair.

    Row ``i`` is cell ``i``'s section rule of ``section_order`` nodes against
    every polygon: the continuous volume potential's target points are a
    quadrature of a self-term that is logarithmic at the cell's own boundary, so
    the node count is the rule and not a resolution knob.  ``refine_order``
    replaces the entries of the pairs :func:`_volume_near_mask` flags, which is
    how the linear Galerkin interaction integrates the near-singular pairs at
    the higher rule while the distant pairs keep the area rule that matches the
    local law.

    The owner of the block is this function: the Galerkin interaction adds it to
    the energy, and the near-field study measures it at two section orders
    rather than rebuilding it.
    """
    from nova.biot.sectionaverage import section_nodes

    packed = packed or _polygon_current_geometry(polygons)
    response = np.empty((len(polygons), len(polygons)))
    pending, pending_weights, first, point_count = [], [], 0, 0
    for cell, polygon in enumerate(polygons):
        points, weights = section_nodes(polygon, section_order)
        pending.append(points)
        pending_weights.append(weights)
        point_count += len(points)
        if point_count < 4096 and cell + 1 < len(polygons):
            continue
        flux = _polygon_current_response(
            polygons, np.concatenate(pending), plan, packed=packed, flux_only=True
        )[0]
        offset = 0
        for local, weight in enumerate(pending_weights):
            response[first + local] = weight @ flux[offset : offset + len(weight)]
            offset += len(weight)
        pending, pending_weights, first, point_count = [], [], cell + 1, 0
    if refine_order is not None and refine_order > section_order:
        near = _volume_near_mask(polygons)
        if near.any():
            refined = _volume_near_entries(
                polygons, plan=plan, packed=packed, section_order=refine_order
            )
            response[near] = refined[near]
    return response


def _volume_near_entries(polygons, *, plan, packed, section_order):
    """Return the refined section quadrature of every near pair's potential.

    Each cell is sampled at ``section_order`` nodes and only against the
    polygons its row of :func:`_volume_near_mask` marks, so the refinement costs
    the near columns alone.
    """
    from nova.biot.sectionaverage import section_nodes

    near = _volume_near_mask(polygons)
    entries = np.zeros((len(polygons), len(polygons)))
    for cell in np.flatnonzero(near.any(axis=1)):
        mask = near[cell]
        points, weights = section_nodes(polygons[cell], section_order)
        flux = _polygon_current_response(
            polygons, points, plan, packed=packed, flux_only=True, columns=mask
        )[0]
        entries[cell, mask] = weights @ flux
    return entries


def linear_galerkin_cell_interaction(polygons, *, plan: TilePlan, order: int = 24):
    """Return the linear Galerkin B/M operator and its volume Gram blocks.

    For any affine M, integration by parts gives the same flux pairing as its
    bound currents: affine boundary sheets plus constant curl M in the volume.
    The reciprocal current energy is contracted before the local Gram solve.
    """

    geometry = linear_magnetisation_geometry(polygons)
    atoms = geometry["atoms"]
    packed = _polygon_current_geometry(polygons)
    edge = geometry["edge_coefficient"]
    volume = geometry["volume_coefficient"]
    mutual = _linear_edge_mutual(atoms, plan, order)
    energy = np.asarray((edge @ mutual) @ edge.T)
    del mutual
    boundary_order = max(6, order // 2)
    nodes, weights = np.polynomial.legendre.leggauss(boundary_order)
    parameter, weights = (nodes + 1) / 2, weights / 2
    # Integrate each affine boundary test against uniform polygon flux.
    edge_volume = np.empty((2 * len(atoms), len(polygons)))
    for begin in range(0, len(atoms), 256):
        selected = atoms[begin : begin + 256]
        points = selected[:, :1] + parameter[None, :, None] * (
            selected[:, 1:] - selected[:, :1]
        )
        flux = _polygon_current_response(
            polygons, points.reshape(-1, 2), plan, packed=packed, flux_only=True
        )[0]
        flux = flux.reshape(len(selected), boundary_order, len(polygons))
        moments = np.einsum(
            "eqc,q,qp,e->epc",
            flux,
            weights,
            np.column_stack((np.ones(boundary_order), parameter)),
            np.linalg.norm(selected[:, 1] - selected[:, 0], axis=1),
        )
        edge_volume[2 * begin : 2 * (begin + len(selected))] = moments.reshape(
            -1, len(polygons)
        )
    cross = np.asarray((edge @ edge_volume) @ volume.T)
    energy += cross + cross.T
    del cross, edge_volume
    # The continuous volume potential uses the same area rule as the local law;
    # the logarithmic edge-pair singularities alone need the higher Duffy order,
    # and the near pairs take the refined rule rather than the area rule; both
    # live in the owner :func:`volume_mutual`, which this study reads as well.
    volume_block = volume_mutual(
        polygons,
        plan,
        packed=packed,
        section_order=_volume_section_order(order),
        refine_order=_volume_near_section_order(order),
    )
    energy += np.asarray((volume @ volume_block) @ volume.T)
    energy = (energy + energy.T) / 2
    blocks = geometry["gram"]
    count = len(polygons)
    inverse = np.tile(np.linalg.inv(blocks), (2, 1, 1))
    operator = np.einsum(
        "cij,cjk->cik", inverse, energy.reshape(2 * count, 3, -1)
    ).reshape(6 * count, -1)
    return operator, blocks


def linear_cell_interaction(
    polygons, points, *, plan: TilePlan, order: int = 24, geometry=None
):
    """Evaluate affine M through closed uniform sheets and ring first moments.

    Only the zero-mean affine edge current uses ring quadrature; the constant
    sheet uses the existing exact sheet tile. The curl contribution uses the
    uniform polygon section kernel. Column ``2*a`` of each response row is atom
    ``a`` so the result is linear in the affine state the material solve writes.

    ``geometry`` is the output of :func:`linear_magnetisation_geometry`, passed
    by a caller that has already built it (a source carrying its own geometry)
    so the same cells are not measured twice.
    """
    from nova.biot.greens import traced_filament_greens
    import jax
    import jax.numpy as jnp

    if geometry is None:
        geometry = linear_magnetisation_geometry(polygons)
    atoms = geometry["atoms"]
    edge = geometry["edge_coefficient"]
    radial, vertical = sheet_edge_field(
        points[:, 0],
        points[:, 1],
        atoms[:, 0, 0],
        atoms[:, 0, 1],
        atoms[:, 1, 0],
        atoms[:, 1, 1],
        plan=plan,
    )
    nodes, weights = np.polynomial.legendre.leggauss(order)
    parameter, weights = (nodes + 1) / 2, weights / 2

    @jax.jit
    def moment(target, source):
        psi, br, bz = traced_filament_greens(
            jnp,
            target[:, None, None, 0],
            target[:, None, None, 1],
            source[None, :, :, 0],
            source[None, :, :, 1],
        )
        return jnp.stack((br, bz)) @ jnp.asarray(weights * (parameter - 0.5))

    lengths = np.linalg.norm(atoms[:, 1] - atoms[:, 0], axis=1)
    source = atoms[:, :1] + parameter[None, :, None] * (atoms[:, 1:] - atoms[:, :1])
    remainder = (
        np.asarray(moment(jnp.asarray(points), jnp.asarray(source)))
        * lengths[None, None]
    )
    response = []
    for component, constant in enumerate((radial, vertical)):
        paired = np.stack(
            (constant, constant / 2 + remainder[component]), axis=-1
        ).reshape(len(points), -1)
        response.append(paired @ edge.T)
    current = _polygon_current_response(polygons, points, plan)
    for component in range(2):
        response[component] += current[component + 1] @ geometry["volume_coefficient"].T
    return np.concatenate(response)


def _linear_ring_moments(atoms, points, order):
    """Return the ring-quadrature ``psi`` pieces of each affine edge current.

    Moved here from the source that used to carry its own evaluator, unchanged:
    the uniform sheet's ``psi`` moment and its zero-mean affine remainder about
    the sheet's midpoint, each summed at the Gauss nodes of the edge and scaled
    by the edge length.
    """
    from nova.biot.greens import traced_filament_greens
    import jax
    import jax.numpy as jnp

    nodes, weights = np.polynomial.legendre.leggauss(order)
    parameter, weights = (nodes + 1) / 2, weights / 2
    source = atoms[:, :1] + parameter[None, :, None] * (atoms[:, 1:] - atoms[:, :1])
    lengths = np.linalg.norm(atoms[:, 1] - atoms[:, 0], axis=-1)

    @jax.jit
    def integrate(target, source):
        psi, radial, height = traced_filament_greens(
            jnp,
            target[:, None, None, 0],
            target[:, None, None, 1],
            source[None, :, :, 0],
            source[None, :, :, 1],
        )
        uniform = jnp.asarray(weights)
        centred = jnp.asarray(weights * (parameter - 0.5))
        return jnp.stack(
            (
                psi @ uniform,
                psi @ centred,
                radial @ centred,
                height @ centred,
            )
        )

    return (
        np.asarray(integrate(jnp.asarray(points), jnp.asarray(source)))
        * lengths[None, None]
    )


def linear_cell_flux(
    polygons, points, *, plan: TilePlan, order: int = 24, geometry=None
):
    """Return the ``(T, unknowns)`` poloidal flux [Wb per unit state].

    The flux companion of :func:`linear_cell_interaction`, sharing its geometry
    and its edge pairing. ``geometry`` is the output of
    :func:`linear_magnetisation_geometry`, passed by a source that carries it.
    """
    if geometry is None:
        geometry = linear_magnetisation_geometry(polygons)
    moments = _linear_ring_moments(geometry["atoms"], points, order)
    paired = np.stack((moments[0], moments[0] / 2 + moments[1]), axis=-1)
    paired = paired.reshape(len(points), -1)
    flux = paired @ geometry["edge_coefficient"].T
    current = _polygon_current_response(polygons, points, plan, flux_only=True)
    return flux + np.asarray(current[0] @ geometry["volume_coefficient"].T)
