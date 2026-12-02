r"""Traced free-boundary flux map behind the forward equilibrium solve.

This is the implementation-level operator of
:class:`nova.equilibrium.forward.ForwardProfile`, not a second public
equilibrium problem. It carries one write-then-read cycle of the
free-boundary map: a trial total poloidal flux is read for its topology, the
prescribed flux functions are evaluated on the domains that read labels, and
the resulting cell currents are mapped back to flux through the precomputed
coupling operators. A root of :meth:`ForwardFluxOperator.residual` is a
free-boundary equilibrium.

Without a declared target the supplied source reaches the current image
unchanged. A caller may instead declare a scalar plasma current; the operator
then eliminates one common profile amplitude from the exact clipped current
moments and applies it to every component before forming the flux image.

The operator is a pytree with an explicit ownership boundary. Mesh and
connectivity geometry remain host NumPy state in the pytree definition, while
coupling blocks, prescribed responses, source tables, boundary primitives and
currents are dynamic leaves. A heterogeneous batch can therefore map one
program over member data without tracing a coordinate read or baking one
member's numerical state into the executable.

All fluxes are total poloidal fluxes, :math:`\Phi = 2 \pi R A_\phi` in Wb,
concatenated over the plasma grid nodes, wall nodes and, when present, the
direct pre-clip sample nodes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import InitVar, dataclass, field, fields, is_dataclass
from functools import cached_property
import hashlib
import types
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from nova.biot.null import Null2D, inside_or_near_source_cell
from nova.biot.target import FluxTarget
from nova.equilibrium.clip_quadrature import (
    ClippedCurrentMoments,
    ClippedFieldIntegrals,
    clipped_support_current_moments,
    clipped_support_field_integrals,
    cut_cell_bank_capacity,
)
from nova.equilibrium.cell_partition import cell_partition_geometry
from nova.equilibrium.connectivity_boundary import (
    _points_inside_wall_units,
    traced_boundary_read,
)
from nova.equilibrium.domain import (
    DomainMasks,
    PlasmaDomain,
    saddle_qualified_domains,
)
from nova.equilibrium.flux_surface_connectivity import (
    fit_tensor_spline,
    polish_stationary_points,
)
from nova.equilibrium import gs
from nova.equilibrium.observation import ClippedIntegralMeasure
from nova.equilibrium.separatrix_clip import (
    _SPLINE_BOUNDARY_SEGMENTS,
    _traced_clip,
    AtomicCellMesh,
)
from nova.equilibrium.source import (
    SCALAR_CURRENT_AMPLITUDE_BAND,
    CurrentNormalisationError,
    DomainProfile,
    ForwardSource,
    PolynomialFluxFunction,
)
from nova.equilibrium.stencil_mesh import (
    CellCurrentMoments,
    InteriorCurrentMomentStencil,
    MomentGeometry,
    SharedNodeFluxStencil,
    StencilMesh,
    flux_field_polynomial,
)
from nova.equilibrium.topology import (
    Topology,
    TopologyState,
    private_wall_node_read,
    require_qualified_axis,
)
from nova.linalg.split_spline import fit_split_spline

__all__ = [
    "axis_cell_seed",
    "build_prescribed_field_responses",
    "ForwardOperatorBatch",
    "ForwardFluxOperator",
    "ForwardTopologyState",
    "KernelEvaluations",
    "PrescribedCurrentField",
    "stack_forward_operators",
]

_PRODUCTION_STATIONARY_POINT_CAPACITY = 30
"""Candidate slots retained by the topology reader used by forward solves."""

#: The two boundary cells whose contaminated moments the discriminator
#: reverts to their chord values to test the two-cell-destabilisation arm.
_CHORD_REVERTED_CELLS = (101, 102)


def _dataclass_without_init(cls, names, values):
    """Rebuild immutable geometry around traced array leaves."""
    instance = object.__new__(cls)
    for name, value in zip(names, values, strict=True):
        object.__setattr__(instance, name, value)
    return instance


def _flatten_atomic_mesh(mesh):
    children = (
        mesh.node_coordinates,
        mesh.cell_nodes,
        mesh.cell_vertex_count,
        mesh.centroids,
    )
    auxiliary = (mesh.tolerance, mesh.support_capacity, mesh.contour_capacity)
    return children, auxiliary


def _unflatten_atomic_mesh(auxiliary, children):
    return _dataclass_without_init(
        AtomicCellMesh,
        (
            "node_coordinates",
            "cell_nodes",
            "cell_vertex_count",
            "centroids",
            "tolerance",
            "support_capacity",
            "contour_capacity",
        ),
        (*children, *auxiliary),
    )


def _flatten_shared_flux_stencil(stencil):
    return (stencil.gather_index, stencil.weight), stencil.cell_count


def _unflatten_shared_flux_stencil(cell_count, children):
    return _dataclass_without_init(
        SharedNodeFluxStencil,
        ("gather_index", "weight", "cell_count"),
        (*children, cell_count),
    )


def _flatten_interior_moment_stencil(stencil):
    children = (
        stencil.ring_centre,
        stencil.ring_gather_index,
        stencil.ring_flux_weight,
        stencil.ring_coordinate_scale,
        stencil.ring_sampling_centre,
    )
    return children, (stencil.cell_count, stencil.ring_sample_node_count)


def _unflatten_interior_moment_stencil(auxiliary, children):
    cell_count, sample_count = auxiliary
    return _dataclass_without_init(
        InteriorCurrentMomentStencil,
        (
            "cell_count",
            "ring_centre",
            "ring_gather_index",
            "ring_flux_weight",
            "ring_coordinate_scale",
            "ring_sampling_centre",
            "ring_sample_node_count",
        ),
        (cell_count, *children, sample_count),
    )


def _flatten_moment_geometry(geometry):
    children = (
        geometry.polygons,
        geometry.atomic_mesh,
        geometry.second_moment,
        geometry.shared_flux_stencil,
        geometry.sampling_vertices,
        geometry.sample_node_coordinates,
        geometry.cell_sample_nodes,
        geometry.sample_vertex_count,
    )
    return children, None


def _unflatten_moment_geometry(_auxiliary, children):
    return _dataclass_without_init(
        MomentGeometry,
        (
            "polygons",
            "atomic_mesh",
            "second_moment",
            "shared_flux_stencil",
            "sampling_vertices",
            "sample_node_coordinates",
            "cell_sample_nodes",
            "sample_vertex_count",
        ),
        children,
    )


# These geometry containers are immutable host-built descriptions, but their
# numerical arrays are operands of the forward arithmetic.  Registering those
# arrays as leaves keeps construction on the host while preventing XLA from
# copying a mesh-sized literal into every use of the operator.
jax.tree_util.register_pytree_node(
    AtomicCellMesh, _flatten_atomic_mesh, _unflatten_atomic_mesh
)
jax.tree_util.register_pytree_node(
    SharedNodeFluxStencil,
    _flatten_shared_flux_stencil,
    _unflatten_shared_flux_stencil,
)
jax.tree_util.register_pytree_node(
    InteriorCurrentMomentStencil,
    _flatten_interior_moment_stencil,
    _unflatten_interior_moment_stencil,
)
jax.tree_util.register_pytree_node(
    MomentGeometry, _flatten_moment_geometry, _unflatten_moment_geometry
)


_DYNAMIC_OPERATOR_STATE_NAMES = (
    "area",
    "cell_average_stencil",
    "cell_average_weight",
    "inside_material",
    "moment_geometry",
    "wall_unit_offsets",
    "wall_unit_closed",
    "_wall_unit_vessel",
    "_raster_radius",
    "_raster_height",
    "_material_centroid",
    "topology",
    "_fixed_design_topology",
    "_wall_carrier_index",
    "_x_qualification_distance",
    "_support_moment_stencils",
    "_support_curve_centre",
    "_support_curve_scale",
)

_TOPOLOGY_STATE_NAMES = ("topology", "_fixed_design_topology")
_TOPOLOGY_FIELD_NAMES = (
    "grid",
    "wall",
    "connectivity_radius",
    "connectivity_height",
    "connectivity_rings",
    "connectivity_shared_edges",
    "connectivity_coordinate",
    "connectivity_edge_gather",
    "connectivity_edge_weight",
    "polish_radial",
    "polish_vertical",
    "polish_gather",
    "polish_valid",
    "wall_unit_offsets",
    "wall_unit_closed",
    "wall_unit_vessel",
)


def _flatten_operator_state(name: str, value) -> tuple[object, ...]:
    """Expose topology arrays without invoking its validating constructor."""
    if name not in _TOPOLOGY_STATE_NAMES:
        return (value,)
    return tuple(getattr(value, field_name) for field_name in _TOPOLOGY_FIELD_NAMES)


def _rebuild_operator_state(name: str, values: tuple[object, ...]):
    """Rebuild traced topology data while retaining host construction only."""
    if name not in _TOPOLOGY_STATE_NAMES:
        return values[0]
    topology = object.__new__(Topology)
    for field_name, value in zip(_TOPOLOGY_FIELD_NAMES, values, strict=True):
        setattr(topology, field_name, value)
    return topology


def _compact_cell_indices(selection, capacity: int):
    """Return selected carrier indices without an all-carrier pairwise mask.

    Fixed-size ``nonzero`` lowers its padded selection through a predicate over
    every carrier and every output slot. Selecting the largest boolean values
    yields the same set of live indices with storage linear in the carrier and
    declared bank sizes. Tied live indices may be reordered because every cell
    is integrated independently and scattered back to its own carrier slot.
    """
    if capacity < 1:
        raise ValueError("cut_cell_capacity must be positive")
    selected = jnp.asarray(selection, dtype=bool)
    values, indices = jax.lax.top_k(selected.astype(jnp.int32), capacity)
    return indices, values.astype(bool), jnp.sum(selected, dtype=jnp.int32)


def _cell_banked_current_moments(
    support,
    selection,
    field,
    profile,
    *,
    cut_cell_capacity: int,
) -> ClippedCurrentMoments:
    """Integrate cut supports independently and scatter them beside whole cells.

    The high-capacity exact polygons occupy only the compact cut-cell bank. A
    sequential fixed-capacity scan gives the integrator one cell's support and
    polynomial at a time, so differentiation retains neither all-cell pairwise
    predicates nor one high-order quadrature workspace per carried cell. Whole
    cells retain the existing 24-vertex integration, and each cut-cell
    calculation is unchanged before its result is scattered to the original
    carrier index.
    """
    selected = jnp.asarray(selection, dtype=bool)
    boundary = selected & jnp.asarray(support.boundary, dtype=bool)
    whole = selected & jnp.asarray(support.included, dtype=bool) & ~boundary
    whole_moments = clipped_support_current_moments(
        support,
        whole,
        field,
        profile,
        cut_cell_capacity=1,
    )

    capacity = int(cut_cell_capacity)
    cell_count = support.support_vertices.shape[0]
    cut_index, active, cut_count = _compact_cell_indices(boundary, capacity)

    def gather_rows(tree):
        def gather(value):
            array = jnp.asarray(value)
            if array.ndim and array.shape[0] == cell_count:
                return array[cut_index]
            return jnp.broadcast_to(array, (capacity,) + array.shape)

        return jax.tree.map(gather, tree)

    compact_support = gather_rows(support)
    compact_field = gather_rows(field)

    def integrate_one(one_support, one_field, live):
        singleton_support = jax.tree.map(lambda value: value[None, ...], one_support)
        singleton_field = jax.tree.map(lambda value: value[None, ...], one_field)
        moments = clipped_support_current_moments(
            singleton_support,
            jnp.asarray([live]),
            singleton_field,
            profile,
            cut_cell_capacity=1,
        )
        return jax.tree.map(lambda value: value[0], moments)

    def integrate_and_scatter(carried, rows):
        one_support, one_field, live, index = rows
        cut_moments = integrate_one(one_support, one_field, live)

        def scatter_one(carried_value, cut_value):
            contribution = jnp.where(
                live, cut_value, jnp.zeros((), dtype=cut_value.dtype)
            )
            return carried_value.at[index].add(contribution)

        updated = jax.tree.map(scatter_one, carried, cut_moments)
        return updated, None

    combined, _ = jax.lax.scan(
        integrate_and_scatter,
        whole_moments,
        (compact_support, compact_field, active, cut_index),
    )
    return ClippedCurrentMoments(
        *(jnp.where(cut_count > capacity, jnp.nan, value) for value in combined)
    )


def _cell_banked_field_integrals(
    support,
    selection,
    field,
    pressure,
    boundary_pressure,
    flux_span,
    *,
    cut_cell_capacity: int,
) -> ClippedFieldIntegrals:
    """Integrate observable fields with one high-capacity cut cell at a time.

    This is the observation counterpart of
    :func:`_cell_banked_current_moments`. Whole cells retain the authored
    low-capacity quadrature and each cut polygon retains the exact same rule;
    only the independent cells' evaluation schedule changes.
    """
    selected = jnp.asarray(selection, dtype=bool)
    boundary = selected & jnp.asarray(support.boundary, dtype=bool)
    whole = selected & jnp.asarray(support.included, dtype=bool) & ~boundary
    whole_integrals = clipped_support_field_integrals(
        support,
        whole,
        field,
        pressure,
        boundary_pressure,
        flux_span,
        cut_cell_capacity=1,
    )

    capacity = int(cut_cell_capacity)
    cell_count = support.support_vertices.shape[0]
    cut_index, active, cut_count = _compact_cell_indices(boundary, capacity)

    def gather_rows(tree):
        def gather(value):
            array = jnp.asarray(value)
            if array.ndim and array.shape[0] == cell_count:
                return array[cut_index]
            return jnp.broadcast_to(array, (capacity,) + array.shape)

        return jax.tree.map(gather, tree)

    compact_support = gather_rows(support)
    compact_field = gather_rows(field)

    def integrate_one(one_support, one_field, live):
        singleton_support = jax.tree.map(lambda value: value[None, ...], one_support)
        singleton_field = jax.tree.map(lambda value: value[None, ...], one_field)
        integrals = clipped_support_field_integrals(
            singleton_support,
            jnp.asarray([live]),
            singleton_field,
            pressure,
            boundary_pressure,
            flux_span,
            cut_cell_capacity=1,
        )
        return jax.tree.map(lambda value: value[0], integrals)

    def integrate_and_scatter(carried, rows):
        one_support, one_field, live, index = rows
        cut_integrals = integrate_one(one_support, one_field, live)

        def scatter_one(carried_value, cut_value):
            contribution = jnp.where(
                live, cut_value, jnp.zeros((), dtype=cut_value.dtype)
            )
            return carried_value.at[index].add(contribution)

        updated = jax.tree.map(scatter_one, carried, cut_integrals)
        return updated, None

    combined, _ = jax.lax.scan(
        integrate_and_scatter,
        whole_integrals,
        (compact_support, compact_field, active, cut_index),
    )
    return ClippedFieldIntegrals(
        *(jnp.where(cut_count > capacity, jnp.nan, value) for value in combined)
    )


class _ExactClipLevel(NamedTuple):
    """Dynamic spline and local-polynomial values for exact support tracing."""

    surface: object
    local_coefficient: jax.Array
    centre: jax.Array
    scale: jax.Array

    def for_cell(self, index):
        """Bind one local fallback row while sharing the global spline patch."""
        return self._replace(
            local_coefficient=jnp.asarray(self.local_coefficient)[index][None, :],
            centre=jnp.asarray(self.centre)[index][None, :],
            scale=jnp.asarray(self.scale)[index][None, :],
        )

    def __call__(self, points):
        spline_level = -self.surface._patch_evaluation(
            self.surface.level_set_coefficients,
            points[..., 0],
            points[..., 1],
        ).value
        local = (points - self.centre[:, None, :]) / self.scale[:, None, :]
        radial, vertical = local[..., 0], local[..., 1]
        coefficient = self.local_coefficient
        local_level = (
            coefficient[:, None, 0]
            + coefficient[:, None, 1] * radial
            + coefficient[:, None, 2] * vertical
            + coefficient[:, None, 3] * radial**2
            + coefficient[:, None, 4] * radial * vertical
            + coefficient[:, None, 5] * vertical**2
        )
        return jnp.where(self.surface.fit_executed, spline_level, local_level)


def _polished_level_root(chord, normal, lower, upper, evaluator):
    """Return the existing fixed-budget normal root without changing arithmetic."""
    root = jnp.zeros(chord.shape[:-1], dtype=chord.dtype)
    difference_step = jnp.asarray(1.0e-5, dtype=chord.dtype)

    def polish(_iteration, current):
        point = chord + current[..., None] * normal[:, None, :]
        offset = difference_step * normal[:, None, :]
        value = evaluator(point)
        derivative = (evaluator(point + offset) - evaluator(point - offset)) / (
            2.0 * difference_step
        )
        safe_derivative = jnp.where(
            jnp.abs(derivative) > jnp.finfo(chord.dtype).tiny,
            derivative,
            1.0,
        )
        candidate = jnp.clip(current - value / safe_derivative, lower, upper)
        return jnp.where(
            jnp.abs(derivative) > jnp.finfo(chord.dtype).tiny,
            candidate,
            current,
        )

    root = jax.lax.fori_loop(0, 12, polish, root)
    root = root.at[:, 0].set(0.0)
    root = root.at[:, -1].set(0.0)
    return root


@jax.custom_jvp
def _implicit_level_root(chord, normal, lower, upper, evaluator):
    """Polish the primal root while exposing its fixed-root derivative.

    The primal remains the fixed twelve-step polish.  Its tangent is evaluated
    from the converged level-set equation instead of retaining every spline
    evaluation made by those steps, so reverse-mode workspace is proportional
    to the number of edge roots rather than the polish history.
    """
    return _polished_level_root(chord, normal, lower, upper, evaluator)


@_implicit_level_root.defjvp
def _implicit_level_root_jvp(primals, tangents):
    chord, normal, lower, upper, evaluator = primals
    chord_tangent, normal_tangent, lower_tangent, upper_tangent, evaluator_tangent = (
        tangents
    )
    root = _polished_level_root(chord, normal, lower, upper, evaluator)

    def residual_at_fixed_root(carried_chord, carried_normal, carried_evaluator):
        point = carried_chord + root[..., None] * carried_normal[:, None, :]
        return carried_evaluator(point)

    _value, partial_tangent = jax.jvp(
        residual_at_fixed_root,
        (chord, normal, evaluator),
        (chord_tangent, normal_tangent, evaluator_tangent),
    )

    def residual_at_root(candidate):
        point = chord + candidate[..., None] * normal[:, None, :]
        return evaluator(point)

    _value, root_derivative = jax.jvp(
        residual_at_root,
        (root,),
        (jnp.ones_like(root),),
    )
    derivative_is_valid = jnp.abs(root_derivative) > jnp.finfo(root.dtype).tiny
    safe_derivative = jnp.where(derivative_is_valid, root_derivative, 1.0)
    implicit_tangent = jnp.where(
        derivative_is_valid,
        -partial_tangent / safe_derivative,
        0.0,
    )
    tangent = jnp.where(
        root <= lower,
        lower_tangent,
        jnp.where(root >= upper, upper_tangent, implicit_tangent),
    )
    tangent = tangent.at[:, 0].set(0.0)
    tangent = tangent.at[:, -1].set(0.0)
    return root, tangent


def _implicit_traced_level_arc(start, end, evaluator, inside_vertex):
    """Trace the original arc with one implicit derivative per polished root."""
    parameter = jnp.linspace(
        0.0,
        1.0,
        _SPLINE_BOUNDARY_SEGMENTS + 1,
        dtype=start.dtype,
    )
    chord = start[:, None, :] + parameter[None, :, None] * (end - start)[:, None, :]
    delta = end - start
    normal = jnp.stack((-delta[:, 1], delta[:, 0]), axis=1)
    squared_length = jnp.sum(delta**2, axis=1)
    safe_squared_length = jnp.maximum(squared_length, jnp.finfo(start.dtype).tiny)
    chord_midpoint = 0.5 * (start + end)
    inside_side = jnp.sum((inside_vertex - chord_midpoint) * normal, axis=1)
    side = jnp.where(inside_side < 0.0, 1.0, -1.0)
    local_extent = jnp.minimum(
        jnp.linalg.norm(inside_vertex - chord_midpoint, axis=1)
        / jnp.sqrt(safe_squared_length),
        1.0,
    )
    signed_extent = side * jnp.maximum(local_extent, 32.0 * jnp.finfo(start.dtype).eps)
    lower = jnp.minimum(signed_extent, 0.0)[:, None]
    upper = jnp.maximum(signed_extent, 0.0)[:, None]
    root = _implicit_level_root(chord, normal, lower, upper, evaluator)
    return chord + root[..., None] * normal[:, None, :]


def _substitute_chord_cell_supports(exact, chord, cell_indices, participation):
    """Return the exact support with named cells' geometry reverted to chord.

    The curved clip expands each cell's polygon to the spline-segment
    capacity while the chord clip holds the atomic capacity, so the chord
    vertex geometry is padded before selection and the per-cell scalar and
    small-moment fields are spliced directly.
    """
    import jax.numpy as jnp

    cell_count = exact.vertex_count.shape[0]
    substitute = (
        jnp.zeros(cell_count, dtype=bool)
        .at[jnp.asarray(cell_indices, dtype=jnp.int32)]
        .set(True)
    )
    mask1 = substitute[:, None]
    mask2 = substitute[:, None, None]
    mask3 = substitute[:, None, None, None]
    exact_capacity = exact.support_vertices.shape[1]
    chord_capacity = chord.support_vertices.shape[1]
    if exact_capacity < chord_capacity:
        raise ValueError(
            f"cannot substitute chord support (capacity {chord_capacity}) "
            f"into exact support (capacity {exact_capacity})"
        )
    vertex_pad = (
        (0, 0),
        (0, exact_capacity - chord_capacity),
        (0, 0),
    )
    branch_pad = (
        (0, 0),
        (0, 0),
        (0, exact_capacity - chord_capacity),
        (0, 0),
    )
    mixed = exact._replace(
        support_vertices=jnp.where(
            mask2,
            jnp.pad(chord.support_vertices, vertex_pad),
            exact.support_vertices,
        ),
        vertex_count=jnp.where(substitute, chord.vertex_count, exact.vertex_count),
        area=jnp.where(substitute, chord.area, exact.area),
        full_area=jnp.where(substitute, chord.full_area, exact.full_area),
        first_area_moment=jnp.where(
            mask1, chord.first_area_moment, exact.first_area_moment
        ),
        second_area_moment=jnp.where(
            mask2, chord.second_area_moment, exact.second_area_moment
        ),
        branch_vertex_count=jnp.where(
            mask1, chord.branch_vertex_count, exact.branch_vertex_count
        ),
        branch_area=jnp.where(mask1, chord.branch_area, exact.branch_area),
        branch_first_area_moment=jnp.where(
            mask2, chord.branch_first_area_moment, exact.branch_first_area_moment
        ),
        branch_second_area_moment=jnp.where(
            mask3, chord.branch_second_area_moment, exact.branch_second_area_moment
        ),
        branch_support_vertices=jnp.where(
            mask3,
            jnp.pad(chord.branch_support_vertices, branch_pad),
            exact.branch_support_vertices,
        ),
    )
    return mixed.qualify(participation)


@jax.jit
def axis_cell_seed(coordinate, axis, inside_material):
    """Return the hex cell owning a continuous axis and its usable material mask.

    The topology grid stores one coordinate per plasma cell. Cell ownership is
    the nearest-centre Voronoi partition of the centre-first hex mesh, including
    at a wall-trimmed support whose stored material flag was decided from the
    cell centre. A continuous magnetic axis inside that support must remain an
    occupiable flood seed even when the centre-only material flag is false.
    Exactly that owning cell is admitted; no neighbouring material flag changes.
    """
    point = jnp.asarray(coordinate)
    continuous_axis = jnp.asarray(axis, dtype=point.dtype)
    material = jnp.asarray(inside_material, dtype=bool)
    distance_squared = jnp.sum((point - continuous_axis) ** 2, axis=1)
    owner = jnp.argmin(distance_squared)
    seed = jnp.arange(point.shape[0]) == owner
    return seed, material | seed


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ForwardTopologyState:
    """Topology landmarks plus one achieved connectivity classification."""

    axis: jax.Array
    axis_flux: jax.Array
    boundary: jax.Array
    boundary_flux: jax.Array
    x_point: jax.Array
    x_point_flux: jax.Array
    wall_point: jax.Array
    wall_point_flux: jax.Array
    _class_margin_read: Callable[[], jax.Array] = field(repr=False)

    @cached_property
    def _class_margin(self) -> jax.Array:
        """Cache the single saddle-aware connectivity comparator read."""

        return self._class_margin_read()

    @property
    def class_margin(self) -> jax.Array:
        """Return the continuous saddle-aware connectivity margin."""

        return self._class_margin

    @property
    def class_determinate(self) -> jax.Array:
        """Return whether the connectivity comparator resolved a class."""

        return jnp.logical_not(jnp.isnan(self.class_margin))

    @property
    def diverted(self) -> jax.Array:
        """Return the achieved saddle-aware class.

        Positive infinity is a resolved diverted result. A NaN margin remains
        explicitly indeterminate through :attr:`class_determinate`; the
        Boolean is false so an unresolved class cannot qualify a diverted
        branch.
        """

        return self.class_determinate & (self.class_margin >= 0)

    @property
    def flux_span(self) -> jax.Array:
        """Return the total poloidal flux [Wb] from the axis to the boundary."""
        return self.boundary_flux - self.axis_flux

    def tree_flatten(self):
        """Return landmarks and both values from one comparator read."""

        class_margin = self.class_margin
        return (
            (
                self.axis,
                self.axis_flux,
                self.boundary,
                self.boundary_flux,
                self.x_point,
                self.x_point_flux,
                self.wall_point,
                self.wall_point_flux,
                self.class_determinate & (class_margin >= 0),
                class_margin,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Rebuild a topology state without carrying a callable as a leaf."""
        del aux_data
        *landmarks, _diverted, class_margin = children
        return cls(*landmarks, lambda: class_margin)


class _FrozenTopologyPartition(NamedTuple):
    """Discrete topology authority retained through one Newton solve."""

    label: jax.Array
    topology: TopologyState
    profile_support: object
    residual_shadow: jax.Array


def _structured_grid_axes(coordinate) -> tuple[np.ndarray, np.ndarray]:
    """Recover the tensor-product axes carried by a forward grid."""
    points = np.asarray(coordinate, dtype=np.float64)
    radius = np.unique(points[:, 0])
    height = np.unique(points[:, 1])
    expected = np.c_[
        np.repeat(radius, height.size),
        np.tile(height, radius.size),
    ]
    if points.shape != expected.shape or not np.allclose(
        points, expected, rtol=0.0, atol=0.0
    ):
        raise ValueError("connectivity topology requires a tensor-product forward grid")
    return radius, height


# Local quadratic roots carry an admitted positional error of one tenth of
# their source-cell pitch.
_NULL_MERGE_PITCH_FRACTION = 0.10


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _FixedDesignNull2D:
    """Generate typed local roots, then polish contained representatives.

    A quadratic on each cell's own centroid and authored sampling vertices
    supplies its stationary point. Carriers without direct sampling vertices
    use their centroid ring. The cyclic crossing count is diagnostic only.
    The complete-map tensor spline polishes admitted roots on raster carriers;
    unsupported carriers retain the typed local roots with explicit receipts.
    """

    locator: Null2D
    fit_weight: jax.Array = field(repr=False)
    spline_radial: jax.Array = field(repr=False)
    spline_vertical: jax.Array = field(repr=False)
    spline_shape: tuple[int, int]
    structured: bool
    extremum_polarity: int | None
    fit_locator: Null2D
    source_edge_start: jax.Array = field(repr=False)
    source_edge_end: jax.Array = field(repr=False)
    source_edge_valid: jax.Array = field(repr=False)
    source_pitch: jax.Array = field(repr=False)
    source_wall_interior: jax.Array = field(repr=False)
    wall_coordinate: jax.Array = field(repr=False)
    wall_offsets: jax.Array = field(repr=False)
    wall_closed: jax.Array = field(repr=False)
    wall_vessel: jax.Array = field(repr=False)
    direct_sample_count: int

    @classmethod
    def from_locator(
        cls,
        locator: Null2D,
        extremum_polarity: int | None = None,
        *,
        sample_coordinate=None,
        cell_sample_nodes=None,
        cell_polygons=None,
        cell_area=None,
        wall_coordinate=None,
        wall_offsets=None,
        wall_closed=None,
        wall_vessel=None,
    ) -> _FixedDesignNull2D:
        """Precompute own-node quadratic weights and source containment geometry."""
        if extremum_polarity not in (-1, 1, None):
            raise ValueError("extremum polarity must be either -1 or 1")
        fit_locator = locator
        direct_sample_count = 0
        if sample_coordinate is not None and cell_sample_nodes is not None:
            sample_nodes = np.asarray(cell_sample_nodes, dtype=np.intp)
            if sample_nodes.shape[1] == 6 and np.all(sample_nodes >= 0):
                coordinate = np.vstack((locator.coordinate, sample_coordinate))
                stencil = np.column_stack(
                    (
                        np.arange(locator.node_number),
                        locator.node_number + sample_nodes,
                    )
                )
                fit_locator = Null2D.from_coordinates(
                    coordinate,
                    stencil,
                    maxsize=locator.maxsize,
                    precision=locator.precision,
                )
                direct_sample_count = len(sample_coordinate)
        source = np.asarray(fit_locator.stencil[:, 0], dtype=np.intp)
        if cell_polygons is None:
            polygons = [
                np.asarray(fit_locator.coordinate)[row[1:]]
                for row in np.asarray(fit_locator.stencil)
            ]
        else:
            polygons = [np.asarray(cell_polygons[index]) for index in source]
        width = max(6, max(len(polygon) for polygon in polygons))
        edge_start = np.zeros((len(source), width, 2), dtype=np.float64)
        edge_end = np.zeros_like(edge_start)
        edge_valid = np.zeros((len(source), width), dtype=bool)
        for index, polygon in enumerate(polygons):
            count = len(polygon)
            edge_start[index, :count] = polygon
            edge_end[index, :count] = np.roll(polygon, -1, axis=0)
            edge_valid[index, :count] = True
        if cell_area is None:
            pitch = np.max(
                np.linalg.norm(
                    np.asarray(fit_locator.coordinate)[
                        np.asarray(fit_locator.stencil)[:, 1:]
                    ]
                    - np.asarray(fit_locator.physical_origin)[:, None, :],
                    axis=-1,
                ),
                axis=1,
            )
        else:
            pitch = np.full(len(source), np.sqrt(np.median(np.asarray(cell_area))))
        wall = (
            np.empty((0, 2)) if wall_coordinate is None else np.asarray(wall_coordinate)
        )
        offsets = (
            np.asarray((0, len(wall)))
            if wall_offsets is None
            else np.asarray(wall_offsets)
        )
        closed = (
            np.ones(len(offsets) - 1, dtype=bool)
            if wall_closed is None
            else np.asarray(wall_closed)
        )
        vessel = (
            np.ones(len(offsets) - 1, dtype=bool)
            if wall_vessel is None
            else np.asarray(wall_vessel)
        )
        # A source polygon plus its proximity band fits inside this origin ball.
        # If the ball cannot touch any wall segment, containment is invariant.
        origin = np.asarray(fit_locator.physical_origin)
        radius = (
            np.asarray(
                [
                    np.max(np.linalg.norm(polygon - centre, axis=1))
                    for polygon, centre in zip(polygons, origin, strict=True)
                ]
            )
            + 0.25 * pitch
        )
        wall_interior = np.zeros(len(source), dtype=bool)
        if len(wall):
            from shapely.geometry import LineString, Point, Polygon

            vessel_regions = [
                Polygon(wall[offsets[i] : offsets[i + 1]])
                for i in range(len(closed))
                if closed[i] and vessel[i]
            ]
            material_regions = [
                Polygon(wall[offsets[i] : offsets[i + 1]])
                for i in range(len(closed))
                if closed[i] and not vessel[i]
            ]
            boundaries = [
                LineString(np.vstack((unit, unit[:1])) if closed[i] else unit)
                for i in range(len(closed))
                if len(unit := wall[offsets[i] : offsets[i + 1]]) >= 2
            ]
            tolerance = max(
                1.0e-12, 16 * np.finfo(np.float64).eps * max(1.0, np.max(np.abs(wall)))
            )
            for index, centre in enumerate(origin):
                point = Point(centre)
                wall_interior[index] = (
                    any(region.contains(point) for region in vessel_regions)
                    and not any(region.covers(point) for region in material_regions)
                    and all(
                        boundary.distance(point) > radius[index] + tolerance
                        for boundary in boundaries
                    )
                )
        local = np.asarray(fit_locator.local_coordinate_stencil, dtype=np.float64)
        radial = local[..., 0]
        vertical = local[..., 1]
        design = np.stack(
            (
                radial**2,
                vertical**2,
                radial,
                vertical,
                radial * vertical,
                np.ones_like(radial),
            ),
            axis=-1,
        )
        weight = np.linalg.pinv(design)
        try:
            radial_axis, vertical_axis = _structured_grid_axes(locator.coordinate)
        except ValueError:
            radial_axis = np.empty(0, dtype=np.float64)
            vertical_axis = np.empty(0, dtype=np.float64)
            spline_shape = (0, 0)
            structured = False
        else:
            spline_shape = (radial_axis.size, vertical_axis.size)
            structured = True
        return cls(
            locator=locator,
            fit_weight=jnp.asarray(weight, locator.fit_dtype),
            spline_radial=jnp.asarray(radial_axis, dtype=locator.fit_dtype),
            spline_vertical=jnp.asarray(vertical_axis, dtype=locator.fit_dtype),
            spline_shape=spline_shape,
            structured=structured,
            extremum_polarity=extremum_polarity,
            fit_locator=fit_locator,
            source_edge_start=jnp.asarray(edge_start),
            source_edge_end=jnp.asarray(edge_end),
            source_edge_valid=jnp.asarray(edge_valid),
            source_pitch=jnp.asarray(pitch),
            source_wall_interior=jnp.asarray(wall_interior),
            wall_coordinate=jnp.asarray(wall),
            wall_offsets=jnp.asarray(offsets, dtype=jnp.int32),
            wall_closed=jnp.asarray(closed),
            wall_vessel=jnp.asarray(vessel),
            direct_sample_count=direct_sample_count,
        )

    @property
    def coordinate(self):
        """Return the physical grid-node coordinates."""
        return self.locator.coordinate

    @property
    def node_number(self):
        """Return the physical grid-node count."""
        return self.locator.node_number

    @property
    def fit_dtype(self):
        """Return the dtype of the local quadratic fits."""
        return self.locator.fit_dtype

    def _local_fit_census(self, psi):
        """Fit finite typed roots inside or near their own source cells."""
        sampled = jnp.asarray(psi, dtype=self.fit_dtype)[self.fit_locator.stencil]
        # Keep the sample reduction identical for scalar and vmapped fields.
        coefficient = jnp.sum(self.fit_weight * sampled[:, None, :], axis=-1)
        # Conditioning is relative to curvature, independent of flux amplitude.
        curvature_scale = jnp.max(jnp.abs(coefficient[..., (0, 1, 4)]), axis=-1)
        scaled = (
            coefficient
            / jnp.where(curvature_scale > 0.0, curvature_scale, 1.0)[..., None]
        )
        determinant = 4.0 * scaled[..., 0] * scaled[..., 1] - scaled[..., 4] ** 2
        determinant_floor = 64.0 * jnp.finfo(coefficient.dtype).eps
        nonsingular = (curvature_scale > 0.0) & (
            jnp.abs(determinant) > determinant_floor
        )
        safe_determinant = jnp.where(nonsingular, determinant, 1.0)
        local_radial = (
            scaled[..., 4] * scaled[..., 3] - 2.0 * scaled[..., 1] * scaled[..., 2]
        ) / safe_determinant
        local_vertical = (
            scaled[..., 4] * scaled[..., 2] - 2.0 * scaled[..., 0] * scaled[..., 3]
        ) / safe_determinant
        local_flux = (
            coefficient[..., 0] * local_radial**2
            + coefficient[..., 1] * local_vertical**2
            + coefficient[..., 2] * local_radial
            + coefficient[..., 3] * local_vertical
            + coefficient[..., 4] * local_radial * local_vertical
            + coefficient[..., 5]
        )
        kind = jnp.where(
            determinant < 0.0,
            0.0,
            jnp.where(
                (coefficient[..., 0] > 0.0) & (coefficient[..., 1] > 0.0),
                -1.0,
                jnp.where(
                    (coefficient[..., 0] < 0.0) & (coefficient[..., 1] < 0.0),
                    1.0,
                    jnp.nan,
                ),
            ),
        )
        origin = self.fit_locator.physical_origin
        scale = self.fit_locator.physical_scale
        physical = origin + jnp.stack((local_radial, local_vertical), axis=-1) * scale
        result = jnp.column_stack((physical, local_flux, kind))
        near_cell = inside_or_near_source_cell(
            physical,
            self.source_edge_start,
            self.source_edge_end,
            self.source_edge_valid,
            0.25 * self.source_pitch,
        )
        finite = nonsingular & near_cell & jnp.all(jnp.isfinite(result), axis=1)
        if self.wall_coordinate.shape[0]:
            finite = self._contained_local_roots(physical, finite)
        masks = jnp.stack((finite & (kind != 0.0), finite & (kind == 0.0)))
        return result, masks

    def _contained_local_roots(self, physical, eligible):
        """Check boundary-adjacent eligible roots in bounded wall-test batches."""
        pending = eligible & ~self.source_wall_interior
        count = jnp.sum(pending, dtype=jnp.int32)
        width = min(pending.size, 2 * self.locator.maxsize)
        # Padding permits a final full-width slice without repeating tail roots.
        slots = ((pending.size + width - 1) // width) * width
        index = jnp.where(pending, size=slots, fill_value=0)[0]
        retained = eligible & self.source_wall_interior

        def check_batch(batch, contained):
            selected = jax.lax.dynamic_slice_in_dim(index, batch * width, width)
            active = batch * width + jnp.arange(width) < count
            points = physical[selected]
            inside = _points_inside_wall_units(
                points[:, 0],
                points[:, 1],
                self.wall_coordinate[:, 0],
                self.wall_coordinate[:, 1],
                self.wall_offsets,
                self.wall_closed,
                self.wall_vessel,
            )
            return contained.at[selected].max(active & inside)

        return jax.lax.fori_loop(0, (count + width - 1) // width, check_batch, retained)

    @staticmethod
    def _root_uncertainty(polish, cell_width, domain_scale):
        """Estimate positional root uncertainty from residual and curvature."""
        hessian = polish["hessian"]
        half_trace = 0.5 * (hessian[..., 0, 0] + hessian[..., 1, 1])
        eigen_radius = jnp.sqrt(
            (0.5 * (hessian[..., 0, 0] - hessian[..., 1, 1])) ** 2
            + hessian[..., 0, 1] ** 2
        )
        first_eigenvalue = half_trace + eigen_radius
        second_eigenvalue = half_trace - eigen_radius
        minimum_curvature = jnp.minimum(
            jnp.abs(first_eigenvalue), jnp.abs(second_eigenvalue)
        )
        dtype = polish["position_rz"].dtype
        safe_curvature = jnp.maximum(minimum_curvature, jnp.finfo(dtype).tiny)
        residual_position = polish["gradient_norm"] / safe_curvature
        arithmetic_floor = (
            256.0 * jnp.finfo(dtype).eps * jnp.maximum(domain_scale, cell_width)
        )
        return jnp.maximum(residual_position, arithmetic_floor)

    @staticmethod
    def _deduplicate_type(position, valid, uncertainty):
        """Keep deterministic first representatives of numerically equal roots."""
        slot_count = position.shape[0]
        slot = jnp.arange(slot_count, dtype=jnp.int32)
        representatives = jnp.zeros(slot_count, dtype=bool)
        multiplicity = jnp.zeros(slot_count, dtype=jnp.int32)
        representative_index = jnp.full(slot_count, -1, dtype=jnp.int32)

        def retain_one(index, state):
            retained, counts, parent = state
            distance = jnp.linalg.norm(position - position[index], axis=1)
            same_root = (
                (slot < index)
                & retained
                & valid[index]
                & jnp.isfinite(distance)
                & (distance <= uncertainty + uncertainty[index])
            )
            has_parent = jnp.any(same_root)
            prior = jnp.argmax(same_root).astype(jnp.int32)
            is_representative = valid[index] & ~has_parent
            assigned = jnp.where(
                is_representative,
                index,
                jnp.where(has_parent, prior, jnp.asarray(-1, jnp.int32)),
            )
            retained = retained.at[index].set(is_representative)
            parent = parent.at[index].set(assigned)
            target = jnp.maximum(assigned, 0)
            counts = counts.at[target].add(valid[index].astype(jnp.int32))
            return retained, counts, parent

        return jax.lax.fori_loop(
            0,
            slot_count,
            retain_one,
            (representatives, multiplicity, representative_index),
        )

    def _representative_merge_radius(self):
        """Combine cell-fit discretisation error with the arithmetic radius."""
        roundoff = 256.0 * jnp.finfo(self.fit_dtype).eps * self.source_pitch
        return _NULL_MERGE_PITCH_FRACTION * self.source_pitch + roundoff

    def _seed_representatives(self, candidate, masks, uncertainty):
        """Deduplicate admitted roots in bounded work slots before polishing."""
        # Process the first pending origin and all of its duplicates together.
        # The loop count follows admitted roots, never the full carrier size;
        # vmap therefore does not execute a dormant all-origin fallback lane.
        pending = jnp.any(masks, axis=0)
        representatives = jnp.zeros_like(masks)
        multiplicities = jnp.zeros(masks.shape, dtype=jnp.int32)

        def retain_one(state):
            remaining, retained, counts = state
            index = jnp.argmax(remaining).astype(jnp.int32)
            distance = jnp.linalg.norm(candidate[:, :2] - candidate[index, :2], axis=1)
            same_type = jnp.any(masks & masks[:, index, None], axis=0)
            same_root = (
                remaining
                & same_type
                & jnp.isfinite(distance)
                & (distance <= uncertainty + uncertainty[index])
            )
            retained = retained.at[:, index].set(masks[:, index])
            counts = counts.at[:, index].set(
                jnp.sum(masks & same_root, axis=1, dtype=jnp.int32)
            )
            return remaining & ~same_root, retained, counts

        _, representatives, multiplicities = jax.lax.while_loop(
            lambda state: jnp.any(state[0]),
            retain_one,
            (pending, representatives, multiplicities),
        )
        return representatives, multiplicities

    def _structured_census(self, psi):
        """Return spline-authored candidates and complete fixed-slot telemetry.

        The fixed ``2*maxsize`` work slots hold every admitted origin on
        ordinary fields.  When more origins are admitted than work slots exist,
        the fixed-slot gather would silently drop the tail origins while
        ``compact_valid`` still reads all-true; the census then routes through
        the all-origin lane (one work slot per origin) so the published rows and
        counts are the complete ones, and the exhaustion flag carries the
        truncation visibly.
        """
        radial_count, vertical_count = self.spline_shape
        values = (
            jnp.asarray(psi[: self.node_number], dtype=self.fit_dtype)
            .reshape((radial_count, vertical_count))
            .T
        )
        spline = fit_tensor_spline(self.spline_radial, self.spline_vertical, values)
        ring_coordinate = self.fit_locator.coordinate[self.fit_locator.stencil]
        ring_values = spline(
            ring_coordinate[..., 0].astype(self.fit_dtype),
            ring_coordinate[..., 1].astype(self.fit_dtype),
        )
        crossing_count = self.locator.crossing_count(ring_values)
        diagnostic_ring_mask = jnp.stack(
            (crossing_count == 0, crossing_count == 4), axis=0
        )
        local_candidate, quadratic_mask = self._local_fit_census(psi)
        seed_uncertainty = self._representative_merge_radius()
        ring_mask, _seed_multiplicity = self._seed_representatives(
            local_candidate, quadratic_mask, seed_uncertainty
        )
        admitted = jnp.any(ring_mask, axis=0)
        origin = self.fit_locator.physical_origin.astype(self.fit_dtype)
        neighbours = ring_coordinate[:, 1:] - ring_coordinate[:, :1]
        cell_width = jnp.max(jnp.linalg.norm(neighbours, axis=-1), axis=1).astype(
            self.fit_dtype
        )
        domain_scale = jnp.hypot(
            self.spline_radial[-1] - self.spline_radial[0],
            self.spline_vertical[-1] - self.spline_vertical[0],
        )
        source_origin = self.fit_locator.stencil[:, 0].astype(jnp.int32)
        raw_ring_count = jnp.sum(diagnostic_ring_mask, axis=1, dtype=jnp.int32)
        work_capacity = min(admitted.size, 2 * self.locator.maxsize)
        slots_exhausted = jnp.sum(admitted, dtype=jnp.int32) > work_capacity

        def census_lane(work_slots):
            """Evaluate the census with ``work_slots`` per lane."""
            compact_index = jnp.where(admitted, size=work_slots, fill_value=0)[
                0
            ].astype(jnp.int32)
            compact_valid = jnp.arange(work_slots) < jnp.sum(admitted, dtype=jnp.int32)
            compact_ring_mask = ring_mask[:, compact_index] & compact_valid[None, :]
            compact_seed = local_candidate[compact_index, :2].astype(self.fit_dtype)
            compact_polish = polish_stationary_points(
                spline, compact_seed, compact_valid
            )
            compact_displacement = jnp.linalg.norm(
                compact_polish["position_rz"] - compact_seed, axis=1
            )
            compact_cell_width = cell_width[compact_index]
            compact_within_cell = inside_or_near_source_cell(
                compact_polish["position_rz"],
                self.source_edge_start[compact_index],
                self.source_edge_end[compact_index],
                self.source_edge_valid[compact_index],
                0.25 * self.source_pitch[compact_index],
            )
            if self.wall_coordinate.shape[0]:
                compact_within_cell = compact_within_cell & _points_inside_wall_units(
                    compact_polish["position_rz"][:, 0],
                    compact_polish["position_rz"][:, 1],
                    self.wall_coordinate[:, 0],
                    self.wall_coordinate[:, 1],
                    self.wall_offsets,
                    self.wall_closed,
                    self.wall_vessel,
                )
            expected_hessian_type = jnp.asarray((1, -1), dtype=jnp.int8)[:, None]
            compact_type_agrees = (
                compact_polish["hessian_type"][None, :] == expected_hessian_type
            ) & compact_valid[None, :]
            compact_polished_mask = (
                compact_ring_mask
                & compact_polish["converged"][None, :]
                & compact_within_cell[None, :]
            )
            compact_typed_mask = compact_polished_mask & compact_type_agrees
            compact_root_uncertainty = (
                self._root_uncertainty(compact_polish, compact_cell_width, domain_scale)
                + _NULL_MERGE_PITCH_FRACTION * self.source_pitch[compact_index]
            )
            deduplicated = [
                self._deduplicate_type(
                    compact_polish["position_rz"],
                    compact_typed_mask[index],
                    compact_root_uncertainty,
                )
                for index in range(2)
            ]
            compact_representative_mask = jnp.stack([item[0] for item in deduplicated])
            compact_multiplicity = jnp.stack([item[1] for item in deduplicated])
            compact_representative_index = jnp.stack([item[2] for item in deduplicated])

            compact_hessian = compact_polish["hessian"]
            compact_hessian_determinant = (
                compact_hessian[..., 0, 0] * compact_hessian[..., 1, 1]
                - compact_hessian[..., 0, 1] * compact_hessian[..., 1, 0]
            )
            compact_extremum_kind = -jnp.sign(
                jnp.trace(compact_hessian, axis1=-2, axis2=-1)
            )
            compact_kind = jnp.where(compact_ring_mask[1], 0.0, compact_extremum_kind)
            compact_candidates = jnp.column_stack(
                (
                    compact_polish["position_rz"].astype(jnp.float64),
                    compact_polish["value"].astype(jnp.float64),
                    compact_kind.astype(jnp.float64),
                )
            )
            polished_count = jnp.sum(compact_polished_mask, axis=1, dtype=jnp.int32)
            typed_count = jnp.sum(compact_typed_mask, axis=1, dtype=jnp.int32)
            same_root_count = jnp.sum(
                compact_representative_mask, axis=1, dtype=jnp.int32
            )
            capacity = jnp.full(
                same_root_count.shape, self.locator.maxsize, dtype=jnp.int32
            )
            retained_count = jnp.minimum(same_root_count, capacity)
            retained_index = jnp.stack(
                [
                    jnp.where(mask, size=self.locator.maxsize, fill_value=0)[0]
                    for mask in compact_representative_mask
                ]
            )
            retained_slot = jnp.arange(self.locator.maxsize)[None, :]
            retained_valid = retained_slot < retained_count[:, None]
            retained_multiplicity = jnp.take_along_axis(
                compact_multiplicity, retained_index, axis=1
            )
            retained_multiplicity = jnp.where(retained_valid, retained_multiplicity, 0)

            def retain(values_to_gather, *, trailing=0, fill=0):
                gathered = values_to_gather[retained_index]
                valid_shape = retained_valid.shape + (1,) * trailing
                return jnp.where(
                    retained_valid.reshape(valid_shape),
                    gathered,
                    jnp.asarray(fill, dtype=gathered.dtype),
                )

            def scatter(values_to_scatter):
                trailing_shape = values_to_scatter.shape[1:]
                valid_shape = (work_slots,) + (1,) * len(trailing_shape)
                updates = jnp.where(
                    compact_valid.reshape(valid_shape),
                    values_to_scatter,
                    jnp.zeros((), dtype=values_to_scatter.dtype),
                )
                if values_to_scatter.dtype == jnp.bool_:
                    scattered = (
                        jnp.zeros((admitted.size,) + trailing_shape, dtype=jnp.int32)
                        .at[compact_index]
                        .add(updates.astype(jnp.int32))
                    )
                    return scattered.astype(bool)
                return (
                    jnp.zeros(
                        (admitted.size,) + trailing_shape,
                        dtype=values_to_scatter.dtype,
                    )
                    .at[compact_index]
                    .add(updates)
                )

            polish_position = scatter(compact_polish["position_rz"])
            polish_converged = scatter(compact_polish["converged"])
            displacement = jnp.linalg.norm(polish_position - origin, axis=1)
            requested_displacement = jnp.where(admitted, displacement, jnp.nan)
            within_cell = scatter(compact_within_cell)
            type_agrees = jnp.stack([scatter(item) for item in compact_type_agrees])
            typed_mask = jnp.stack([scatter(item) for item in compact_typed_mask])
            representative_mask = jnp.stack(
                [scatter(item) for item in compact_representative_mask]
            )
            multiplicity = jnp.stack([scatter(item) for item in compact_multiplicity])
            compact_parent_origin = jnp.where(
                compact_representative_index >= 0,
                compact_index[jnp.maximum(compact_representative_index, 0)],
                -1,
            )
            representative_index = jnp.stack(
                [scatter(parent + 1) - 1 for parent in compact_parent_origin]
            )
            arithmetic_floor = (
                256.0
                * jnp.finfo(self.fit_dtype).eps
                * jnp.maximum(domain_scale, cell_width)
            )
            root_uncertainty = jnp.where(
                admitted,
                scatter(compact_root_uncertainty),
                arithmetic_floor,
            )
            polish_value = scatter(compact_polish["value"])
            hessian = scatter(compact_hessian)
            extremum_kind = -jnp.sign(jnp.trace(hessian, axis1=-2, axis2=-1))
            kind = jnp.where(ring_mask[1], 0.0, extremum_kind)
            candidates = jnp.column_stack(
                (
                    polish_position.astype(jnp.float64),
                    polish_value.astype(jnp.float64),
                    kind.astype(jnp.float64),
                )
            )
            spline_gradient = scatter(compact_polish["gradient"])
            spline_gradient_norm = scatter(compact_polish["gradient_norm"])
            hessian_type = scatter(compact_polish["hessian_type"])
            hessian_determinant = scatter(compact_hessian_determinant)

            return {
                "candidate": candidates,
                "ring_crossing_count": crossing_count,
                "ring_admitted_mask": diagnostic_ring_mask,
                "quadratic_admitted_mask": quadratic_mask,
                "seed_representative_mask": ring_mask,
                "local_fit_candidate": local_candidate,
                "ring_resolution_limited": crossing_count == 2,
                "polish_converged": polish_converged,
                "requested_displacement": requested_displacement,
                "cell_width": cell_width,
                "within_cell": within_cell,
                "polish_rejected": ring_mask
                & (~polish_converged[None, :] | ~within_cell[None, :]),
                "hessian_type": hessian_type,
                "hessian_type_agrees": type_agrees,
                "typed_mask": typed_mask,
                "representative_mask": representative_mask,
                "representative_index": representative_index,
                "multiplicity": multiplicity,
                "source_origin_index": source_origin,
                "spline_gradient": spline_gradient,
                "spline_gradient_norm": spline_gradient_norm,
                "spline_hessian_determinant": hessian_determinant,
                "root_uncertainty": root_uncertainty,
                "raw_ring_count": raw_ring_count,
                "polished_count": polished_count,
                "typed_count": typed_count,
                "same_root_count": same_root_count,
                "retained_count": retained_count,
                "capacity": capacity,
                "overflow": same_root_count > capacity,
                "retained_candidate": retain(compact_candidates, trailing=1),
                "retained_valid": retained_valid,
                "retained_representative_origin_index": retain(
                    source_origin[compact_index]
                ),
                "retained_representative_origin_rz": retain(
                    self.fit_locator.physical_origin[compact_index], trailing=1
                ),
                "retained_multiplicity": retained_multiplicity,
                "retained_spline_gradient": retain(
                    compact_polish["gradient"], trailing=1
                ),
                "retained_spline_gradient_norm": retain(
                    compact_polish["gradient_norm"]
                ),
                "retained_spline_hessian_determinant": retain(
                    compact_hessian_determinant
                ),
                "retained_requested_displacement": retain(compact_displacement),
                "retained_root_uncertainty": retain(compact_root_uncertainty),
                "spline_authored": jnp.asarray(True),
            }

        census = jax.lax.cond(
            slots_exhausted,
            lambda: census_lane(admitted.size),
            lambda: census_lane(work_capacity),
        )
        return census | {"census_slots_exhausted": slots_exhausted}

    def _compatibility_census(self, psi):
        """Retain contained quadratic roots on carriers without a tensor map."""
        sampled = jnp.asarray(psi, dtype=self.fit_dtype)[self.fit_locator.stencil]
        crossing_count = self.locator.crossing_count(sampled)
        ring_masks = jnp.stack((crossing_count == 0, crossing_count == 4))
        candidate, masks = self._local_fit_census(psi)
        uncertainty = self._representative_merge_radius()
        representative_mask, multiplicity = self._seed_representatives(
            candidate, masks, uncertainty
        )
        count = jnp.sum(representative_mask, axis=1, dtype=jnp.int32)
        capacity = jnp.full(count.shape, self.locator.maxsize, dtype=jnp.int32)
        retained_count = jnp.minimum(count, capacity)
        index = jnp.stack(
            [
                jnp.where(mask, size=self.locator.maxsize, fill_value=0)[0]
                for mask in representative_mask
            ]
        )
        valid = jnp.arange(self.locator.maxsize)[None, :] < retained_count[:, None]
        source = self.fit_locator.stencil[:, 0].astype(jnp.int32)
        return {
            "candidate": candidate,
            "ring_crossing_count": crossing_count,
            "ring_admitted_mask": ring_masks,
            "ring_resolution_limited": crossing_count == 2,
            "quadratic_admitted_mask": masks,
            "local_fit_candidate": candidate,
            "local_fit_mask": masks,
            "unresolved_local_fit_mask": masks & ~ring_masks,
            "representative_mask": representative_mask,
            "source_origin_index": source,
            "raw_ring_count": jnp.sum(ring_masks, axis=1, dtype=jnp.int32),
            "polished_count": jnp.zeros_like(count),
            "typed_count": jnp.sum(masks, axis=1, dtype=jnp.int32),
            "same_root_count": count,
            "retained_count": retained_count,
            "capacity": capacity,
            "overflow": count > capacity,
            "retained_candidate": jnp.where(valid[..., None], candidate[index], 0.0),
            "retained_valid": valid,
            "retained_representative_origin_index": jnp.where(valid, source[index], 0),
            "retained_representative_origin_rz": jnp.where(
                valid[..., None], self.fit_locator.physical_origin[index], 0.0
            ),
            "retained_multiplicity": jnp.where(
                valid, jnp.take_along_axis(multiplicity, index, axis=1), 0
            ),
            "spline_authored": jnp.asarray(False),
            "census_slots_exhausted": jnp.sum(jnp.any(masks, axis=0), dtype=jnp.int32)
            > min(masks.shape[1], 2 * self.locator.maxsize),
        }

    @jax.jit
    def candidate_census(self, psi):
        """Publish the fixed-shape stationary-point census and its evidence."""
        if self.direct_sample_count and psi.shape[0] != self.fit_locator.node_number:
            raise ValueError(
                "own-node null census requires the direct sampling flux values"
            )
        if self.structured:
            return self._structured_census(psi)
        return self._compatibility_census(psi)

    @jax.jit
    def _candidate_census(self, psi):
        """Return candidates and final same-root representative masks."""
        census = self.candidate_census(psi)
        return census["candidate"], census["representative_mask"]

    @jax.jit
    def candidate_table_status(self, psi):
        """Report pre-capacity counts, overflow, and retained-root telemetry."""
        census = self.candidate_census(psi)
        return census | {
            "candidate_count": census["same_root_count"],
            "truncated": census["overflow"],
        }

    @jax.jit
    def read_census(self, psi):
        """Return published candidate rows with their originating census."""
        census = self.candidate_census(psi)
        extremum_valid = (
            jnp.ones_like(census["retained_valid"][0])
            if self.extremum_polarity is None
            else census["retained_candidate"][0, :, 3]
            == jnp.asarray(
                self.extremum_polarity,
                dtype=census["retained_candidate"].dtype,
            )
        )
        admitted = (
            census["retained_valid"]
            .at[0]
            .set(census["retained_valid"][0] & extremum_valid)
        )
        rows = jnp.where(
            admitted[..., None],
            census["retained_candidate"],
            jnp.full_like(census["retained_candidate"], jnp.nan),
        )
        return rows, census

    @jax.jit
    def __call__(self, psi):
        """Return fixed-capacity, polarity-consistent extrema and saddles."""
        return self.read_census(psi)[0]

    def tree_flatten(self):
        """Return immutable locator and spline geometry as pytree state."""
        children = (
            self.locator,
            self.fit_weight,
            self.spline_radial,
            self.spline_vertical,
            self.fit_locator,
            self.source_edge_start,
            self.source_edge_end,
            self.source_edge_valid,
            self.source_pitch,
            self.source_wall_interior,
            self.wall_coordinate,
            self.wall_offsets,
            self.wall_closed,
            self.wall_vessel,
        )
        return children, {
            "spline_shape": self.spline_shape,
            "structured": self.structured,
            "extremum_polarity": self.extremum_polarity,
            "direct_sample_count": self.direct_sample_count,
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Rebuild a fixed-design locator from JAX pytree state."""
        names = (
            "locator",
            "fit_weight",
            "spline_radial",
            "spline_vertical",
            "fit_locator",
            "source_edge_start",
            "source_edge_end",
            "source_edge_valid",
            "source_pitch",
            "source_wall_interior",
            "wall_coordinate",
            "wall_offsets",
            "wall_closed",
            "wall_vessel",
        )
        return cls(**dict(zip(names, children, strict=True)), **aux_data)


class PoloidalField(NamedTuple):
    """Radial and vertical poloidal-field components on common targets."""

    radial: jax.Array
    vertical: jax.Array


@dataclass(frozen=True)
class PrescribedCurrentField:
    """Fixed currents with exact flux and operator-grid field responses.

    The radial and vertical conductor blocks carry the same circuit columns as
    ``response``.  Each optional plasma tuple carries, in order, the response
    to cell current, radial first moment and vertical first moment.  These are
    interaction matrices: evaluating a field only contracts current vectors
    through blocks built with the Biot kernels when the operator was built.
    """

    response: jnp.ndarray = field(repr=False)
    current: jnp.ndarray = field(repr=False)
    radial_response: jnp.ndarray | None = field(default=None, repr=False)
    vertical_response: jnp.ndarray | None = field(default=None, repr=False)
    plasma_radial_response: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = field(
        default=None, repr=False
    )
    plasma_vertical_response: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = (
        field(default=None, repr=False)
    )

    def __post_init__(self):
        """Validate one response column for every prescribed current."""
        response = jnp.asarray(self.response)
        current = jnp.asarray(self.current)
        if response.ndim != 2:
            raise ValueError("prescribed current response must be a matrix")
        if current.ndim != 1:
            raise ValueError("prescribed current must be a vector")
        if response.shape[1] != current.size:
            raise ValueError(
                "prescribed current response columns must match the current vector"
            )
        object.__setattr__(self, "response", response)
        object.__setattr__(self, "current", current)
        conductor_blocks = (self.radial_response, self.vertical_response)
        if (conductor_blocks[0] is None) != (conductor_blocks[1] is None):
            raise ValueError(
                "radial and vertical field responses must be supplied together"
            )
        plasma_blocks = (
            self.plasma_radial_response,
            self.plasma_vertical_response,
        )
        if (plasma_blocks[0] is None) != (plasma_blocks[1] is None):
            raise ValueError(
                "radial and vertical plasma field responses must be supplied together"
            )
        if conductor_blocks[0] is None:
            if plasma_blocks[0] is not None:
                raise ValueError(
                    "plasma field responses require conductor field responses"
                )
            return
        radial = jnp.asarray(conductor_blocks[0])
        vertical = jnp.asarray(conductor_blocks[1])
        if radial.ndim != 2 or vertical.shape != radial.shape:
            raise ValueError(
                "radial and vertical field responses must be same-shaped matrices"
            )
        if radial.shape[1] != current.size:
            raise ValueError(
                "field response columns must match the prescribed current vector"
            )
        object.__setattr__(self, "radial_response", radial)
        object.__setattr__(self, "vertical_response", vertical)
        if plasma_blocks[0] is None:
            return
        radial_plasma = tuple(jnp.asarray(block) for block in plasma_blocks[0])
        vertical_plasma = tuple(jnp.asarray(block) for block in plasma_blocks[1])
        if len(radial_plasma) != 3 or len(vertical_plasma) != 3:
            raise ValueError(
                "plasma field response must carry current and two first moments"
            )
        expected_shape = radial_plasma[0].shape
        if (
            len(expected_shape) != 2
            or expected_shape[0] != radial.shape[0]
            or any(block.shape != expected_shape for block in radial_plasma)
            or any(block.shape != expected_shape for block in vertical_plasma)
        ):
            raise ValueError(
                "plasma field response matrices must share grid rows and cell columns"
            )
        object.__setattr__(self, "plasma_radial_response", radial_plasma)
        object.__setattr__(self, "plasma_vertical_response", vertical_plasma)

    @property
    def circuit_count(self) -> int:
        """Return the number of prescribed circuit currents."""
        return self.current.size

    def flux(self, current=None) -> jax.Array:
        """Return the prescribed conductor flux [Wb] at every target.

        An explicitly supplied vector replaces the stored circuit state.  The
        response remains immutable geometry while same-shaped current edits
        stay ordinary traced data.
        """
        conductor = self.current if current is None else jnp.asarray(current)
        if conductor.shape != self.current.shape:
            raise ValueError(
                "prescribed current must match the stored circuit vector shape"
            )
        return self.response @ conductor

    def flux_delta(self, current_delta) -> jax.Array:
        """Return the flux image of one same-shaped circuit-current edit [Wb]."""
        delta = jnp.asarray(current_delta, dtype=self.current.dtype)
        if delta.shape != self.current.shape:
            raise ValueError(
                "prescribed current delta must match the stored circuit vector shape"
            )
        return self.response @ delta

    @property
    def has_field_response(self) -> bool:
        """Return whether exact operator-grid field interactions are carried."""
        return self.radial_response is not None

    @property
    def response_identity(self) -> str:
        """Return one digest over the flux and both field-response families."""
        digest = hashlib.sha256()
        _digest_array(digest, "flux", self.response)
        for name, value in (
            ("radial", self.radial_response),
            ("vertical", self.vertical_response),
        ):
            if value is None:
                digest.update(f"{name}:absent".encode())
            else:
                _digest_array(digest, name, value)
        for name, blocks in (
            ("plasma_radial", self.plasma_radial_response),
            ("plasma_vertical", self.plasma_vertical_response),
        ):
            if blocks is None:
                digest.update(f"{name}:absent".encode())
            else:
                for index, block in enumerate(blocks):
                    _digest_array(digest, f"{name}_{index}", block)
        return digest.hexdigest()

    def poloidal_field(
        self,
        current_moments: CellCurrentMoments | None = None,
        current=None,
    ) -> PoloidalField:
        """Image currents through the exact operator-grid Biot responses [T]."""
        if not self.has_field_response:
            raise ValueError("operator-grid field responses are not available")
        conductor = self.current if current is None else jnp.asarray(current)
        if conductor.shape != self.current.shape:
            raise ValueError(
                "prescribed current must match the stored circuit vector shape"
            )
        radial = self.radial_response @ conductor
        vertical = self.vertical_response @ conductor
        if current_moments is None:
            return PoloidalField(radial, vertical)
        if self.plasma_radial_response is None:
            raise ValueError("plasma field responses are not available")
        moment_shapes = {tuple(jnp.shape(moment)) for moment in current_moments}
        expected = (self.plasma_radial_response[0].shape[1],)
        if moment_shapes != {expected}:
            raise ValueError(
                "plasma current moments must match the field response columns"
            )
        radial = radial + sum(
            block @ moment
            for block, moment in zip(
                self.plasma_radial_response, current_moments, strict=True
            )
        )
        vertical = vertical + sum(
            block @ moment
            for block, moment in zip(
                self.plasma_vertical_response, current_moments, strict=True
            )
        )
        return PoloidalField(radial, vertical)

    def tree_flatten(self):
        """Carry every immutable response block and the traced current as leaves."""
        radial_plasma = (
            (None, None, None)
            if self.plasma_radial_response is None
            else self.plasma_radial_response
        )
        vertical_plasma = (
            (None, None, None)
            if self.plasma_vertical_response is None
            else self.plasma_vertical_response
        )
        return (
            (
                self.response,
                self.current,
                self.radial_response,
                self.vertical_response,
                *radial_plasma,
                *vertical_plasma,
            ),
            {
                "plasma_radial": self.plasma_radial_response is not None,
                "plasma_vertical": self.plasma_vertical_response is not None,
            },
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Rebuild a response carrier without evaluating any interaction."""
        (
            response,
            current,
            radial,
            vertical,
            *plasma,
        ) = children
        radial_plasma = tuple(plasma[:3]) if aux_data["plasma_radial"] else None
        vertical_plasma = tuple(plasma[3:]) if aux_data["plasma_vertical"] else None
        instance = object.__new__(cls)
        object.__setattr__(instance, "response", response)
        object.__setattr__(instance, "current", current)
        object.__setattr__(instance, "radial_response", radial)
        object.__setattr__(instance, "vertical_response", vertical)
        object.__setattr__(instance, "plasma_radial_response", radial_plasma)
        object.__setattr__(instance, "plasma_vertical_response", vertical_plasma)
        return instance


class KernelEvaluations:
    """Count the Biot kernel launches of one operator-grid field-block build.

    A launch returns every field component of one target/source tile, so this
    counts launches rather than sections, ``KernelEvaluations.count`` is zero
    until a build happens, stays put when the built blocks are reused, and
    rises again whenever a changed geometry defeats that reuse -- which is what
    distinguishes a live instrument from a constant.
    """

    __slots__ = ("_count",)

    def __init__(self) -> None:
        self._count = 0

    @property
    def count(self) -> int:
        """Return the kernel evaluations recorded since the last reset."""
        return self._count

    def record(self, evaluations: int) -> None:
        """Add the launches of one field-block build."""
        if evaluations < 0:
            raise ValueError("kernel evaluations cannot be negative")
        self._count += int(evaluations)

    def reset(self) -> None:
        """Return the counter to zero before a measured build."""
        self._count = 0


def _field_block_identity(targets, sections, circuit_of_section, section_weight) -> str:
    """Return a semantic identity for one operator-grid field-block build."""
    digest = hashlib.sha256()
    _digest_array(digest, "targets", np.asarray(targets, dtype=np.float64))
    _digest_array(
        digest,
        "circuit",
        np.asarray(circuit_of_section, dtype=np.int64),
    )
    _digest_array(
        digest,
        "weight",
        np.asarray(section_weight, dtype=np.float64),
    )
    for index, vertices in enumerate(sections):
        _digest_array(
            digest, f"section_{index}", np.asarray(vertices, dtype=np.float64)
        )
    return digest.hexdigest()


def build_prescribed_field_responses(
    targets,
    sections,
    circuit_of_section,
    section_weight,
    *,
    cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    counter: KernelEvaluations | None = None,
    section_blocks: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the radial and vertical operator-grid conductor blocks [T/A].

    ``sections`` are the machine's winding-pack outlines, ``circuit_of_section``
    the zero-based circuit each section belongs to and ``section_weight`` the
    turns-times-multiplier factor the flux block carries for that section, so
    one section contributes to exactly one column of each block.  The kernels
    are the traced Biot owner in :mod:`nova.biot.tiledassembly`, evaluated once
    per tile for both components together.

    ``cache`` maps a semantic identity of the build inputs to the pair of
    blocks.  A cache hit performs no kernel evaluation, which is how an operator
    rebuilt on the same geometry reuses the machine's field tuples; a changed
    target, section outline, circuit map or weight is a different identity and
    is rebuilt.  ``counter`` records the launches made on a miss.

    ``section_blocks`` accepts per-section ``Br`` and ``Bz`` matrices a caller
    already materialised in a wider pass (the production build asks one launch
    for ``Psi``, ``Br`` and ``Bz`` together), so the contraction happens here
    without a second kernel.
    """
    from nova.biot.tiledassembly import section_component_block

    points = np.asarray(targets, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("field-response targets must be an (N, 2) R, Z array")
    circuit = np.asarray(circuit_of_section, dtype=np.int64).reshape(-1)
    weight = np.asarray(section_weight, dtype=np.float64).reshape(-1)
    if circuit.size != len(sections) or weight.size != len(sections):
        raise ValueError("every section needs one circuit index and one weight")
    if circuit.size and int(circuit.min()) < 0:
        raise ValueError("section circuit indices must be zero-based")
    key = _field_block_identity(points, sections, circuit, weight)
    if cache is not None and key in cache:
        return cache[key]
    if section_blocks is None:
        blocks, evaluations = section_component_block(
            points[:, 0].copy(),
            points[:, 1].copy(),
            list(sections),
            components=("Br", "Bz"),
        )
        if counter is not None:
            counter.record(evaluations)
    else:
        blocks = section_blocks
        expected = (points.shape[0], len(sections))
        for name in ("Br", "Bz"):
            matrix = np.asarray(blocks[name], dtype=np.float64)
            if matrix.shape != expected:
                raise ValueError(
                    f"section {name} block has shape {matrix.shape}, "
                    f"expected {expected}"
                )
    circuit_count = 0 if circuit.size == 0 else int(circuit.max()) + 1
    radial = np.zeros((points.shape[0], circuit_count), dtype=np.float64)
    vertical = np.zeros((points.shape[0], circuit_count), dtype=np.float64)
    for index, column in enumerate(circuit):
        radial[:, column] += weight[index] * blocks["Br"][:, index]
        vertical[:, column] += weight[index] * blocks["Bz"][:, index]
    result = (radial, vertical)
    if cache is not None:
        cache[key] = result
    return result


def _host_array(value, *, dtype=None) -> np.ndarray:
    """Return one immutable contiguous host copy of geometric data."""
    array = np.array(value, dtype=dtype, copy=True, order="C")
    if array.ndim:
        array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


def _host_tree(value):
    """Move every array leaf of a geometry pytree onto the host."""
    return jax.tree_util.tree_map(_host_array, value)


def _digest_array(digest: hashlib._Hash, name: str, value) -> None:
    """Add one typed, shaped array to a semantic geometry digest."""
    array = np.ascontiguousarray(np.asarray(value))
    digest.update(name.encode("utf-8"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())


def _digest_static_value(
    digest: hashlib._Hash, name: str, value, seen: set[int]
) -> None:
    """Digest nested host geometry without relying on array equality."""
    if value is None or isinstance(value, str | bytes | int | float | bool):
        digest.update(f"{name}:{value!r}".encode("utf-8"))
        return
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        _digest_array(digest, name, value)
        return
    identity = id(value)
    if identity in seen:
        return
    seen.add(identity)
    digest.update(
        f"{name}:{type(value).__module__}.{type(value).__qualname__}".encode("utf-8")
    )
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            _digest_static_value(digest, f"{name}.{key}", value[key], seen)
        return
    if isinstance(value, tuple | list):
        for index, item in enumerate(value):
            _digest_static_value(digest, f"{name}[{index}]", item, seen)
        return
    if hasattr(value, "__dict__"):
        for key, item in sorted(vars(value).items()):
            _digest_static_value(digest, f"{name}.{key}", item, seen)
        return
    digest.update(repr(value).encode("utf-8"))


def _digest_callable_value(
    digest: hashlib._Hash, name: str, value, seen: set[int]
) -> None:
    """Digest a closure value without admitting an object address as semantics."""
    if value is None or isinstance(value, str | bytes | int | float | bool):
        digest.update(f"{name}:{value!r}".encode("utf-8"))
        return
    if isinstance(value, np.generic):
        _digest_callable_value(digest, name, value.item(), seen)
        return
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        _digest_array(digest, name, value)
        return
    if isinstance(value, type):
        digest.update(
            f"{name}:type:{value.__module__}.{value.__qualname__}".encode("utf-8")
        )
        return
    identity = id(value)
    if identity in seen:
        digest.update(f"{name}:cycle".encode("utf-8"))
        return
    seen.add(identity)
    if isinstance(value, dict):
        digest.update(f"{name}:dict".encode("utf-8"))
        for key in sorted(value, key=repr):
            _digest_callable_value(digest, f"{name}.key", key, seen)
            _digest_callable_value(digest, f"{name}[{key!r}]", value[key], seen)
        return
    if isinstance(value, tuple | list):
        digest.update(f"{name}:{type(value).__qualname__}".encode("utf-8"))
        for index, item in enumerate(value):
            _digest_callable_value(digest, f"{name}[{index}]", item, seen)
        return
    if isinstance(value, frozenset | set):
        digest.update(f"{name}:{type(value).__qualname__}".encode("utf-8"))
        for item in sorted(value, key=repr):
            _digest_callable_value(digest, f"{name}.member", item, seen)
        return
    if is_dataclass(value) and not isinstance(value, type):
        digest.update(
            (
                f"{name}:dataclass:{type(value).__module__}.{type(value).__qualname__}"
            ).encode("utf-8")
        )
        for definition in fields(value):
            _digest_callable_value(
                digest,
                f"{name}.{definition.name}",
                getattr(value, definition.name),
                seen,
            )
        return
    if isinstance(value, types.CodeType):
        digest.update(f"{name}:code".encode("utf-8"))
        digest.update(value.co_code)
        for constant in value.co_consts:
            _digest_callable_value(digest, f"{name}.constant", constant, seen)
        digest.update(repr(value.co_names).encode("utf-8"))
        digest.update(repr(value.co_freevars).encode("utf-8"))
        return
    if isinstance(value, types.FunctionType | types.MethodType):
        digest.update(_callable_semantic_identity(value).encode("ascii"))
        return
    if hasattr(value, "__dict__"):
        digest.update(
            f"{name}:{type(value).__module__}.{type(value).__qualname__}".encode(
                "utf-8"
            )
        )
        for key, item in sorted(vars(value).items()):
            _digest_callable_value(digest, f"{name}.{key}", item, seen)
        return
    raise TypeError(
        "static profile callable closes over a value without a semantic "
        f"representation: {type(value).__module__}.{type(value).__qualname__}"
    )


def _callable_semantic_identity(function: Callable) -> str:
    """Return a content identity for a static callable and its bound values."""
    digest = hashlib.sha256()
    digest.update(
        f"{type(function).__module__}.{type(function).__qualname__}".encode("utf-8")
    )
    code = getattr(function, "__code__", None)
    if code is None:
        code = getattr(getattr(function, "__call__", None), "__code__", None)
    if code is None:
        raise TypeError(
            "static profile callable must expose executable Python code for "
            "semantic batching"
        )
    _digest_callable_value(digest, "code", code, set())
    seen: set[int] = set()
    _digest_callable_value(
        digest, "defaults", getattr(function, "__defaults__", ()) or (), seen
    )
    _digest_callable_value(
        digest, "kwdefaults", getattr(function, "__kwdefaults__", {}) or {}, seen
    )
    closure = getattr(function, "__closure__", ()) or ()
    for index, cell in enumerate(closure):
        _digest_callable_value(digest, f"closure[{index}]", cell.cell_contents, seen)
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class _CallableLayout:
    """Static callable structure plus the positions of its dynamic arrays.

    A callable without pytree leaves is static to JAX, but static does not
    mean that its Python address is part of the operator.  Its identity is a
    digest of the executable code and the values bound through defaults and
    closure cells.  Independently built closures with the same code and bound
    profile tables can therefore share one program, while a changed table or
    default changes the identity and keeps the members on separate programs.
    """

    identity: str
    tree: object | None = field(default=None, compare=False, repr=False)
    static: Callable | None = field(default=None, compare=False, repr=False)

    def __hash__(self) -> int:
        return hash(self.identity)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _CallableLayout) and self.identity == other.identity

    @classmethod
    def flatten(cls, function: Callable) -> tuple[_CallableLayout, tuple[object, ...]]:
        leaves, tree = jax.tree_util.tree_flatten(function)
        dynamic = not (len(leaves) == 1 and leaves[0] is function)
        if dynamic and all(hasattr(leaf, "shape") for leaf in leaves):
            identity = (
                f"dynamic:{type(function).__module__}.{type(function).__qualname__}:"
                f"{tree}"
            )
            return cls(identity=identity, tree=tree), tuple(leaves)
        identity = f"static:{_callable_semantic_identity(function)}"
        return cls(identity=identity, static=function), ()

    def rebuild(self, leaves: tuple[object, ...]) -> Callable:
        if self.tree is None:
            if self.static is None:
                raise TypeError("static profile callable is unavailable")
            return self.static
        return jax.tree_util.tree_unflatten(self.tree, leaves)


@dataclass(frozen=True, eq=False)
class _SourceLayout:
    """Static source structure separated from member-varying profile arrays."""

    identity: str
    source_type: type = field(compare=False, repr=False)
    core_type: type | None = field(compare=False, repr=False)
    core_static_state: dict[str, object] = field(compare=False, repr=False)
    pressure_layout: _CallableLayout | None = field(compare=False, repr=False)
    field_layout: _CallableLayout | None = field(compare=False, repr=False)
    pressure_leaf_count: int = field(compare=False, repr=False)
    static_source: object | None = field(compare=False, repr=False)
    common_sol: object | None = field(compare=False, repr=False)
    private_flux: object | None = field(compare=False, repr=False)
    normalisation: object | None = field(compare=False, repr=False)

    def __hash__(self) -> int:
        return hash(self.identity)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SourceLayout) and self.identity == other.identity

    @classmethod
    def flatten(cls, source: object) -> tuple[_SourceLayout, tuple[object, ...]]:
        if type(source) is not ForwardSource or not isinstance(
            source.core, DomainProfile
        ):
            identity = (
                f"static:{type(source).__module__}.{type(source).__qualname__}:"
                f"{id(source)}"
            )
            return (
                cls(
                    identity=identity,
                    source_type=type(source),
                    core_type=None,
                    core_static_state={},
                    pressure_layout=None,
                    field_layout=None,
                    pressure_leaf_count=0,
                    static_source=source,
                    common_sol=None,
                    private_flux=None,
                    normalisation=None,
                ),
                (),
            )
        pressure_layout, pressure_leaves = _CallableLayout.flatten(source.core.p_prime)
        field_layout, field_leaves = _CallableLayout.flatten(source.core.ff_prime)
        core_static_state = {
            name: value
            for name, value in source.core.__dict__.items()
            if name not in ("p_prime", "ff_prime")
        }
        core_digest = hashlib.sha256()
        _digest_callable_value(
            core_digest,
            "core_static_state",
            core_static_state,
            set(),
        )
        identity = ":".join(
            (
                f"{type(source).__module__}.{type(source).__qualname__}",
                f"{type(source.core).__module__}.{type(source.core).__qualname__}",
                pressure_layout.identity,
                field_layout.identity,
                core_digest.hexdigest(),
                str(int(source.normalisation)),
                f"common={id(source.common_sol)}",
                f"private={id(source.private_flux)}",
            )
        )
        layout = cls(
            identity=identity,
            source_type=type(source),
            core_type=type(source.core),
            core_static_state=core_static_state,
            pressure_layout=pressure_layout,
            field_layout=field_layout,
            pressure_leaf_count=len(pressure_leaves),
            static_source=None,
            common_sol=source.common_sol,
            private_flux=source.private_flux,
            normalisation=source.normalisation,
        )
        children = (
            source.boundary_pressure,
            source.boundary_field_function,
            *pressure_leaves,
            *field_leaves,
        )
        return layout, children

    def rebuild(self, leaves: tuple[object, ...]) -> object:
        if self.static_source is not None:
            return self.static_source
        boundary_pressure, boundary_field_function, *profile_leaves = leaves
        pressure_leaves = tuple(profile_leaves[: self.pressure_leaf_count])
        field_leaves = tuple(profile_leaves[self.pressure_leaf_count :])
        core = object.__new__(self.core_type)
        for name, value in self.core_static_state.items():
            object.__setattr__(core, name, value)
        object.__setattr__(
            core, "p_prime", self.pressure_layout.rebuild(pressure_leaves)
        )
        object.__setattr__(core, "ff_prime", self.field_layout.rebuild(field_leaves))
        source = object.__new__(self.source_type)
        object.__setattr__(source, "core", core)
        object.__setattr__(source, "boundary_pressure", boundary_pressure)
        object.__setattr__(source, "boundary_field_function", boundary_field_function)
        object.__setattr__(source, "common_sol", self.common_sol)
        object.__setattr__(source, "private_flux", self.private_flux)
        object.__setattr__(source, "normalisation", self.normalisation)
        return source


@dataclass(frozen=True, eq=False)
class _OperatorPytreeAux:
    """Hashable geometry identity with the first member's host payload."""

    identity: str
    geometry_identity: str
    operator_type: type = field(compare=False, repr=False)
    source_layout: _SourceLayout = field(compare=False, repr=False)
    static_state: dict[str, object] = field(compare=False, repr=False)
    dynamic_state_names: tuple[str, ...] = field(compare=False, repr=False)
    dynamic_state_widths: tuple[int, ...] = field(compare=False, repr=False)
    dynamic_extra_names: tuple[str, ...] = field(compare=False, repr=False)
    prescribed: bool = field(compare=False, repr=False)

    def __hash__(self) -> int:
        return hash(self.identity)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _OperatorPytreeAux) and self.identity == other.identity


@dataclass(frozen=True)
class ForwardOperatorBatch:
    """A checked collection of forward operators and its execution route.

    Operators with one batching identity are stacked as a pytree for ``vmap``.
    That identity combines host geometry with static source semantics.  If
    either differs, :meth:`map` runs the members sequentially through one jitted
    callable; members sharing an identity reuse that callable's compiled program
    while genuinely different operators compile independently.
    """

    operators: tuple[ForwardFluxOperator, ...]
    geometry_groups: tuple[tuple[int, ...], ...] = field(init=False)
    stacked: ForwardFluxOperator | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.operators:
            raise ValueError("an operator batch needs at least one member")
        if not all(isinstance(item, ForwardFluxOperator) for item in self.operators):
            raise TypeError("operator batch members must be ForwardFluxOperator values")
        groups: dict[str, list[int]] = {}
        for index, operator in enumerate(self.operators):
            groups.setdefault(operator._batch_identity(), []).append(index)
        object.__setattr__(
            self, "geometry_groups", tuple(tuple(group) for group in groups.values())
        )
        stacked = None
        if len(groups) == 1:
            stacked = jax.tree_util.tree_map(
                lambda *values: jnp.stack(values), *self.operators
            )
        object.__setattr__(self, "stacked", stacked)

    @property
    def geometry_identical(self) -> bool:
        """Return whether all members share one stackable batching identity."""
        return len(self.geometry_groups) == 1

    @property
    def width(self) -> int:
        """Return the number of member operators."""
        return len(self.operators)

    def map(self, function: Callable, *member_arguments):
        """Map one member solve over the checked operator collection."""
        if self.stacked is not None:
            return jax.vmap(function)(self.stacked, *member_arguments)
        compiled = jax.jit(function)
        results = []
        for index, operator in enumerate(self.operators):
            arguments = jax.tree_util.tree_map(
                lambda value: value[index], member_arguments
            )
            results.append(compiled(operator, *arguments))
        return tuple(results)


def stack_forward_operators(operators) -> ForwardOperatorBatch:
    """Assert batch geometry and select stacked or sequential execution."""
    return ForwardOperatorBatch(tuple(operators))


def point_route_current(source, radius, area, masks, stencil, weight):
    """Return the value-only route's cell integrals on one read domain mask.

    The route samples the current density at cell centres and averages it over
    the cubic cell rule, so a cell whose centre crosses the plasma edge drops
    its contribution from the finite edge value to zero at once. ``stencil`` is
    ``None`` where the rule is switched off and the centre sample carries the
    integral alone.
    """
    point_current = source.cell_current(radius, area, masks)
    if stencil is None:
        return point_current
    density = point_current / area
    gathered = density[stencil]
    average = jnp.einsum("ni,i->n", gathered, weight)
    return jnp.where(masks.profile_participation, average * area, 0.0)


@jax.tree_util.register_pytree_node_class
@dataclass
class ForwardFluxOperator:
    """Map a trial poloidal flux to the flux its plasma current generates."""

    grid: FluxTarget
    wall: FluxTarget
    source: ForwardSource
    external_current: jnp.ndarray = field(repr=False)
    area: jnp.ndarray = field(repr=False)
    cell_average_stencil: jnp.ndarray | None = field(repr=False, default=None)
    cell_average_weight: jnp.ndarray | None = field(repr=False, default=None)
    polarity: int = 1
    inside_material: jnp.ndarray | None = field(repr=False, default=None)
    moment_geometry: MomentGeometry | None = field(repr=False, default=None)
    sample: FluxTarget | None = field(repr=False, default=None)
    use_linear_moments: bool = field(repr=False, default=True)
    wall_unit_offsets: object = field(repr=False, default=None)
    wall_unit_closed: object = field(repr=False, default=None)
    wall_unit_kinds: tuple[str, ...] | None = field(repr=False, default=None)
    clip_mode: str = field(repr=False, default="chord")
    prescribed_current_field: InitVar[PrescribedCurrentField | None] = None
    prescribed_field: PrescribedCurrentField | None = field(
        init=False, repr=False, default=None
    )

    def __init_subclass__(cls, **kwargs):
        """Give operator specialisations the same host/member pytree boundary."""
        super().__init_subclass__(**kwargs)
        jax.tree_util.register_pytree_node_class(cls)

    def __post_init__(self, prescribed_current_field: PrescribedCurrentField | None):
        """Build the topology read and default the material mask."""
        if self.clip_mode not in {"chord", "exact", "chord_cells"}:
            raise ValueError(f"unknown support clip mode {self.clip_mode!r}")
        self.prescribed_field = prescribed_current_field
        self.external_current = jnp.asarray(self.external_current)
        if type(self.source) is ForwardSource:
            object.__setattr__(
                self.source,
                "boundary_pressure",
                jnp.asarray(self.source.boundary_pressure),
            )
            object.__setattr__(
                self.source,
                "boundary_field_function",
                jnp.asarray(self.source.boundary_field_function),
            )
        self.area = _host_array(self.area, dtype=np.float64)
        self.grid.null = _host_tree(self.grid.null)
        self.wall.null = _host_tree(self.wall.null)
        wall_node_count = self.wall.node_number
        offsets = (
            np.asarray([0, wall_node_count], dtype=np.int32)
            if self.wall_unit_offsets is None
            else np.asarray(self.wall_unit_offsets, dtype=np.int32)
        )
        if (
            offsets.ndim != 1
            or offsets.size < 2
            or offsets[0] != 0
            or offsets[-1] != wall_node_count
            or np.any(np.diff(offsets) < 2)
        ):
            raise ValueError(
                "wall unit offsets must start at zero, end at the node count, "
                "and delimit units with at least two nodes"
            )
        unit_count = offsets.size - 1
        closed = (
            np.ones(unit_count, dtype=bool)
            if self.wall_unit_closed is None
            else np.asarray(self.wall_unit_closed, dtype=bool)
        )
        kinds = (
            ("vessel",) * unit_count
            if self.wall_unit_kinds is None
            else tuple(self.wall_unit_kinds)
        )
        if closed.shape != (unit_count,):
            raise ValueError("wall closure flags must carry one value per unit")
        if len(kinds) != unit_count or not set(kinds) <= {"vessel", "material"}:
            raise ValueError("wall kinds must name vessel or material once per unit")
        self.wall_unit_offsets = _host_array(offsets, dtype=np.int32)
        self.wall_unit_closed = _host_array(closed, dtype=bool)
        self.wall_unit_kinds = kinds
        self._wall_unit_vessel = _host_array(
            np.asarray([kind == "vessel" for kind in kinds]), dtype=bool
        )
        if self.sample is not None:
            self.sample.null = _host_tree(self.sample.null)
        if self.cell_average_stencil is not None:
            self.cell_average_stencil = _host_array(
                self.cell_average_stencil, dtype=np.int32
            )
            self.cell_average_weight = _host_array(
                self.cell_average_weight, dtype=self.area.dtype
            )
        if self.inside_material is None:
            self.inside_material = _host_array(
                np.ones(self.grid.node_number, dtype=bool)
            )
        else:
            self.inside_material = _host_array(self.inside_material, dtype=bool)
        try:
            raster_radius, raster_height = _structured_grid_axes(self.grid.coordinate)
        except ValueError:
            self._raster_radius = None
            self._raster_height = None
            self._raster_shape = None
        else:
            self._raster_radius = _host_array(raster_radius, dtype=np.float64)
            self._raster_height = _host_array(raster_height, dtype=np.float64)
            self._raster_shape = (raster_radius.size, raster_height.size)
        if self.area.shape != (self.grid.node_number,):
            raise ValueError("area must carry one control area per grid node")
        if (
            self.cell_average_stencil is not None
            and self.cell_average_stencil.shape != (self.grid.node_number, 5)
        ):
            raise ValueError("cell-average stencil must carry five nodes per grid cell")
        if self.cell_average_stencil is not None and self.cell_average_weight.shape != (
            5,
        ):
            raise ValueError("cell-average weights must carry five fixed entries")
        if self.inside_material.shape != (self.grid.node_number,):
            raise ValueError("inside_material must carry one flag per grid node")
        material_flag = np.asarray(self.inside_material, dtype=bool)
        grid_coordinate_host = np.asarray(self.grid.coordinate, dtype=np.float64)
        centroid = (
            grid_coordinate_host[material_flag].mean(axis=0)
            if material_flag.any()
            else grid_coordinate_host.mean(axis=0)
        )
        self._material_centroid = _host_array(centroid, dtype=np.float64)
        polygons = (
            self.moment_geometry.polygons
            if self.moment_geometry is not None
            else tuple(np.zeros((3, 2)) for _ in range(self.grid.node_number))
        )
        partition_rings, partition_edges = cell_partition_geometry(
            self.grid.coordinate, self.grid.null.stencil, polygons
        )
        edge_parameter = np.asarray((0.0, 0.5, 1.0))
        edge_points = partition_edges[..., :1, :] + edge_parameter[
            None, None, :, None
        ] * (partition_edges[..., 1:, :] - partition_edges[..., :1, :])
        edge_mesh = StencilMesh(
            np.asarray(self.grid.coordinate),
            np.asarray(self.grid.null.stencil),
            np.asarray(self.area),
        )
        edge_stencil = edge_mesh.shared_node_flux_stencil(edge_points.reshape((-1, 2)))
        edge_gather = edge_stencil.gather_index.reshape((*edge_points.shape[:-1], -1))
        edge_weight = edge_stencil.weight.reshape((*edge_points.shape[:-1], -1))
        topology_geometry = {
            "connectivity_rings": _host_array(partition_rings, dtype=np.int32),
            "connectivity_shared_edges": _host_array(partition_edges),
            "connectivity_coordinate": _host_array(self.grid.coordinate),
            "connectivity_edge_gather": _host_array(edge_gather, dtype=np.int32),
            "connectivity_edge_weight": _host_array(edge_weight),
            "wall_unit_offsets": self.wall_unit_offsets,
            "wall_unit_closed": self.wall_unit_closed,
            "wall_unit_vessel": self._wall_unit_vessel,
        }
        self.topology = _host_tree(
            Topology(self.grid.null, self.wall.null, **topology_geometry)
        )
        production_locator = self.grid.null.with_capacity(
            max(self.grid.null.maxsize, _PRODUCTION_STATIONARY_POINT_CAPACITY)
        )
        self._fixed_design_topology = _host_tree(
            Topology(
                _FixedDesignNull2D.from_locator(
                    production_locator,
                    self.polarity,
                    sample_coordinate=None
                    if self.sample is None
                    else self.sample.coordinate,
                    cell_sample_nodes=None
                    if self.moment_geometry is None
                    else self.moment_geometry.cell_sample_nodes,
                    cell_polygons=None
                    if self.moment_geometry is None
                    else self.moment_geometry.polygons,
                    cell_area=self.area,
                    wall_coordinate=self.wall.coordinate,
                    wall_offsets=self.wall_unit_offsets,
                    wall_closed=self.wall_unit_closed,
                    wall_vessel=self._wall_unit_vessel,
                ),
                self.wall.null,
                **topology_geometry,
            )
        )
        wall_to_cell_distance = np.sum(
            (
                np.asarray(self.wall.coordinate)[:, None, :]
                - np.asarray(self.grid.coordinate)[None, :, :]
            )
            ** 2,
            axis=-1,
        )
        self._wall_carrier_index = _host_array(
            np.argmin(wall_to_cell_distance, axis=1), dtype=np.int32
        )
        grid_coordinate = np.asarray(self.grid.coordinate)
        radial_steps = np.diff(np.unique(grid_coordinate[:, 0]))
        vertical_steps = np.diff(np.unique(grid_coordinate[:, 1]))
        grid_steps = np.concatenate(
            (radial_steps[radial_steps > 0.0], vertical_steps[vertical_steps > 0.0])
        )
        self._x_qualification_distance = _host_array(
            1.5 * np.max(grid_steps) if grid_steps.size else 0.0,
            dtype=self.area.dtype,
        )
        if (
            self.prescribed_field is not None
            and self.prescribed_field.response.shape[0] != self.node_number
        ):
            raise ValueError(
                "prescribed current response rows must match every operator target"
            )
        if (
            self.moment_geometry is not None
            and len(self.moment_geometry.polygons) != self.grid.node_number
        ):
            raise ValueError("moment geometry must carry one polygon per grid node")
        if self.moment_geometry is not None and self.use_linear_moments:
            if self.sample is None:
                raise ValueError(
                    "linear current moments require direct pre-clip sample targets"
                )
            if self.sample.node_number != len(
                self.moment_geometry.sample_node_coordinates
            ):
                raise ValueError(
                    "direct sample target rows must match the moment sampling nodes"
                )
            self._build_support_moment_stencils()
            ring_centres = np.concatenate(
                [stencil.ring_centre for stencil in self._support_moment_stencils]
            )
            self._cut_cell_bank_capacity = cut_cell_bank_capacity(
                self.moment_geometry.atomic_mesh.centroids, ring_centres
            )
        for name in self._dynamic_extra_names():
            setattr(self, name, jnp.asarray(getattr(self, name)))
        self._geometry_identity = self._compute_geometry_identity()

    def _dynamic_extra_names(self) -> tuple[str, ...]:
        """Return specialised member scalars that must enter the trace as data."""
        return tuple(
            name
            for name in (
                "declared_axis_flux",
                "declared_boundary_flux",
                "declared_support",
            )
            if name in self.__dict__
        )

    def _compute_geometry_identity(self) -> str:
        """Return an exact digest of every host-owned geometry input."""
        digest = hashlib.sha256()
        digest.update(
            f"{type(self).__module__}.{type(self).__qualname__}".encode("utf-8")
        )
        geometry = {
            "grid_null": self.grid.null,
            "wall_null": self.wall.null,
            "sample_null": None if self.sample is None else self.sample.null,
            "area": self.area,
            "cell_average_stencil": self.cell_average_stencil,
            "cell_average_weight": self.cell_average_weight,
            "inside_material": self.inside_material,
            "moment_geometry": self.moment_geometry,
            "polarity": self.polarity,
            "use_linear_moments": self.use_linear_moments,
            "wall_unit_offsets": self.wall_unit_offsets,
            "wall_unit_closed": self.wall_unit_closed,
            "wall_unit_kinds": self.wall_unit_kinds,
            "prescribed_response_identity": (
                None
                if self.prescribed_field is None
                else self.prescribed_field.response_identity
            ),
        }
        dynamic_extras = set(self._dynamic_extra_names())
        base_fields = {
            "grid",
            "wall",
            "source",
            "external_current",
            "area",
            "cell_average_stencil",
            "cell_average_weight",
            "polarity",
            "inside_material",
            "moment_geometry",
            "sample",
            "use_linear_moments",
            "prescribed_field",
            "wall_unit_offsets",
            "wall_unit_closed",
            "wall_unit_kinds",
        }
        geometry["specialisation"] = {
            name: value
            for name, value in self.__dict__.items()
            if name not in base_fields
            and name not in dynamic_extras
            and not name.startswith("_")
        }
        _digest_static_value(digest, "operator_geometry", geometry, set())
        return digest.hexdigest()

    @property
    def geometry_identity(self) -> str:
        """Return the digest of host geometry independent of member data."""
        if "_geometry_identity" not in self.__dict__:
            self._geometry_identity = self._compute_geometry_identity()
        return self._geometry_identity

    def _batch_identity(self, source_layout: _SourceLayout | None = None) -> str:
        """Return the host-and-static identity required for pytree stacking."""
        if source_layout is None:
            source_layout, _ = _SourceLayout.flatten(self.source)
        return ":".join(
            (
                self.geometry_identity,
                source_layout.identity,
                f"prescribed={self.prescribed_field is not None}",
                f"sample={self.sample is not None}",
            )
        )

    @property
    def program_identity(self) -> str:
        """Return the mesh and static evaluator identity of one solve program."""
        return self.tree_flatten()[1].identity

    def with_source(self, source: ForwardSource) -> ForwardFluxOperator:
        """Return this mesh with compatible flux-function arguments replaced.

        The callable representation and every coefficient shape are static
        program properties.  Their numerical leaves are per-slice operands, so
        replacing them does not rebuild geometry or select another executable.
        """
        current_layout, current_leaves = _SourceLayout.flatten(self.source)
        source_layout, source_leaves = _SourceLayout.flatten(source)
        if current_layout != source_layout:
            raise ValueError(
                "request source_profile must use this profile's static "
                "flux-function representation"
            )
        current_signature = tuple(
            (tuple(np.shape(value)), np.asarray(value).dtype.str)
            for value in current_leaves
        )
        source_signature = tuple(
            (tuple(np.shape(value)), np.asarray(value).dtype.str)
            for value in source_leaves
        )
        if source_signature != current_signature:
            raise ValueError(
                "request source_profile coefficient and normalisation arguments "
                "must match this profile's shapes and dtypes"
            )
        instance = object.__new__(type(self))
        instance.__dict__ = self.__dict__.copy()
        instance.source = source
        return instance

    def with_clip_mode(self, clip_mode: str) -> ForwardFluxOperator:
        """Build an operator whose support clip is explicit request state."""
        if clip_mode not in {"chord", "exact", "chord_cells"}:
            raise ValueError(f"unknown support clip mode {clip_mode!r}")
        instance = object.__new__(type(self))
        instance.__dict__ = self.__dict__.copy()
        instance.clip_mode = clip_mode
        return instance

    @property
    def _active_support_clip_mode(self) -> str:
        """Return the support mode selected for this operator."""
        return self.clip_mode

    def tree_flatten(self):
        """Separate traced arithmetic arrays from immutable host metadata."""
        source_layout, source_children = _SourceLayout.flatten(self.source)
        dynamic_extra_names = self._dynamic_extra_names()
        dynamic_state_names = tuple(
            name for name in _DYNAMIC_OPERATOR_STATE_NAMES if name in self.__dict__
        )
        dynamic_state_values = tuple(
            _flatten_operator_state(name, getattr(self, name))
            for name in dynamic_state_names
        )
        dynamic_state_widths = tuple(len(values) for values in dynamic_state_values)
        excluded = {
            "grid",
            "wall",
            "sample",
            "source",
            "external_current",
            "prescribed_field",
            *dynamic_state_names,
            *dynamic_extra_names,
        }
        static_state = {
            name: value for name, value in self.__dict__.items() if name not in excluded
        }
        prescribed = self.prescribed_field is not None
        geometry_identity = self.geometry_identity
        prescribed_children = (
            (None,) * 10
            if self.prescribed_field is None
            else self.prescribed_field.tree_flatten()[0]
        )
        children = (
            self.grid,
            self.wall,
            self.sample,
            self.external_current,
            *prescribed_children,
            *source_children,
            *(value for values in dynamic_state_values for value in values),
            *(getattr(self, name) for name in dynamic_extra_names),
        )
        layout = tuple(
            (tuple(value.shape), str(value.dtype))
            for value in jax.tree_util.tree_leaves(children)
            if hasattr(value, "shape")
        )
        static_controls = tuple(
            (name, repr(value))
            for name, value in sorted(static_state.items())
            if name != "_geometry_identity"
        )
        identity = repr(
            (
                type(self),
                source_layout.identity,
                static_controls,
                str(jax.tree_util.tree_structure(children)),
                layout,
            )
        )
        aux = _OperatorPytreeAux(
            identity=identity,
            geometry_identity=geometry_identity,
            operator_type=type(self),
            source_layout=source_layout,
            static_state=static_state,
            dynamic_state_names=dynamic_state_names,
            dynamic_state_widths=dynamic_state_widths,
            dynamic_extra_names=dynamic_extra_names,
            prescribed=prescribed,
        )
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux: _OperatorPytreeAux, children):
        """Rebuild a traced member while reusing the first member's geometry."""
        del cls
        (
            grid,
            wall,
            sample,
            external_current,
            prescribed_response,
            prescribed_current,
            prescribed_radial,
            prescribed_vertical,
            prescribed_plasma_radial_current,
            prescribed_plasma_radial_radial,
            prescribed_plasma_radial_vertical,
            prescribed_plasma_vertical_current,
            prescribed_plasma_vertical_radial,
            prescribed_plasma_vertical_vertical,
            *tail,
        ) = children
        extra_count = len(aux.dynamic_extra_names)
        dynamic_state_count = sum(aux.dynamic_state_widths)
        # Source children precede the fixed operator-state leaves.  Their exact
        # count is already encoded by the tail positions rather than recomputed
        # from callable objects, which may themselves carry traced leaves.
        source_count = len(tail) - dynamic_state_count - extra_count
        source_tail = tuple(tail[:source_count])
        dynamic_state_leaves = tuple(
            tail[source_count : source_count + dynamic_state_count]
        )
        extra_values = tuple(tail[-extra_count:] if extra_count else ())
        instance = object.__new__(aux.operator_type)
        for name, value in aux.static_state.items():
            setattr(instance, name, value)
        instance.grid = grid
        instance.wall = wall
        instance.sample = sample
        instance.source = aux.source_layout.rebuild(source_tail)
        instance.external_current = external_current
        if aux.prescribed:
            prescribed_field = object.__new__(PrescribedCurrentField)
            object.__setattr__(prescribed_field, "response", prescribed_response)
            object.__setattr__(prescribed_field, "current", prescribed_current)
            object.__setattr__(prescribed_field, "radial_response", prescribed_radial)
            object.__setattr__(
                prescribed_field, "vertical_response", prescribed_vertical
            )
            object.__setattr__(
                prescribed_field,
                "plasma_radial_response",
                (
                    None
                    if prescribed_plasma_radial_current is None
                    else (
                        prescribed_plasma_radial_current,
                        prescribed_plasma_radial_radial,
                        prescribed_plasma_radial_vertical,
                    )
                ),
            )
            object.__setattr__(
                prescribed_field,
                "plasma_vertical_response",
                (
                    None
                    if prescribed_plasma_vertical_current is None
                    else (
                        prescribed_plasma_vertical_current,
                        prescribed_plasma_vertical_radial,
                        prescribed_plasma_vertical_vertical,
                    )
                ),
            )
            instance.prescribed_field = prescribed_field
        else:
            instance.prescribed_field = None
        offset = 0
        for name, width in zip(
            aux.dynamic_state_names, aux.dynamic_state_widths, strict=True
        ):
            values = dynamic_state_leaves[offset : offset + width]
            setattr(instance, name, _rebuild_operator_state(name, values))
            offset += width
        for name, value in zip(aux.dynamic_extra_names, extra_values, strict=True):
            setattr(instance, name, value)
        return instance

    def _build_support_moment_stencils(self) -> None:
        """Build the fixed own-node projection for every support."""
        coordinate = np.asarray(self.grid.coordinate, dtype=np.float64)
        ring = np.asarray(self.grid.null.stencil, dtype=np.intp)
        area = np.asarray(self.area, dtype=np.float64)
        polygon_size = np.asarray(
            [len(polygon) for polygon in self.moment_geometry.polygons]
        )
        sample_size = np.asarray(self.moment_geometry.sample_vertex_count)
        stencils = []
        for vertex_count in (4, 6):
            support_centre = np.flatnonzero(sample_size == vertex_count)
            if len(support_centre) == 0:
                continue
            selected = (polygon_size[ring[:, 0]] == vertex_count) & (
                sample_size[ring[:, 0]] == vertex_count
            )
            mesh = StencilMesh(coordinate, ring[selected], area)
            stencil = mesh.current_moment_stencil(
                support_centre=support_centre,
                sampling_node_coordinate=self.moment_geometry.sample_node_coordinates,
                sampling_cell_node=self.moment_geometry.cell_sample_nodes[
                    :, :vertex_count
                ],
            )
            stencils.append(stencil)
        self._support_moment_stencils = tuple(stencils)
        curve_centre = np.zeros((self.grid.node_number, 2), dtype=np.float64)
        curve_scale = np.ones((self.grid.node_number, 2), dtype=np.float64)
        for stencil in stencils:
            curve_centre[stencil.ring_centre] = stencil.ring_sampling_centre
            curve_scale[stencil.ring_centre] = stencil.ring_coordinate_scale
        self._support_curve_centre = _host_array(curve_centre, dtype=np.float64)
        self._support_curve_scale = _host_array(curve_scale, dtype=np.float64)

    @property
    def node_number(self) -> int:
        """Return the length of the physical and direct-sample flux vector."""
        direct = 0 if self.sample is None else self.sample.node_number
        return self.grid.node_number + self.wall.node_number + direct

    @property
    def physical_node_number(self) -> int:
        """Return the centre and wall prefix consumed by topology and receipts."""
        return self.grid.node_number + self.wall.node_number

    @property
    def radius(self) -> jax.Array:
        """Return the radius [m] of every plasma grid node."""
        return self.grid.coordinate[:, 0]

    def connectivity_grid_axes(
        self,
    ) -> tuple[jax.Array, jax.Array, tuple[int, int]]:
        """Return structured radius, height, and shape for connectivity reads."""
        radius, height = _structured_grid_axes(self.grid.coordinate)
        return (
            jnp.asarray(radius, dtype=jnp.float64),
            jnp.asarray(height, dtype=jnp.float64),
            (radius.size, height.size),
        )

    def raster_geometry(self) -> tuple[jax.Array, jax.Array, tuple[int, int]]:
        """Return the rectangular receipt geometry cached with the operator."""
        if self._raster_shape is None:
            raise ValueError("raster receipts require a tensor-product forward grid")
        return self._raster_radius, self._raster_height, self._raster_shape

    def raster_image(
        self,
        current_moments: CellCurrentMoments,
        current=None,
        prescribed_current=None,
    ) -> jax.Array:
        """Evaluate the grid from the exact conductor and plasma currents."""
        external = self.external(current, prescribed_current)[: self.grid.node_number]
        return external + self.grid.internal(current_moments)

    def connectivity_axis_seed(self, axis) -> tuple[jax.Array, jax.Array]:
        """Return the owning axis cell and the material mask used by its flood."""
        return axis_cell_seed(self.grid.coordinate, axis, self.inside_material)

    def _independent_rescue_axis(self, vmap_o) -> jax.Array:
        """Return the raw O extremum nearest the material centroid.

        Chosen from the un-ranked, un-qualified candidate table by proximity
        to a fixed geometric prior alone, so it carries no dependence on
        which candidate the first admission pass ranked highest. Widening
        material by this candidate's own cell can therefore only ever help
        the same candidate a correct first pass already selected, never
        substitute a different one in its place.
        """
        distance2 = jnp.sum((vmap_o[:, :2] - self._material_centroid) ** 2, axis=1)
        distance2 = jnp.where(jnp.isfinite(vmap_o[:, 0]), distance2, jnp.inf)
        return vmap_o[jnp.argmin(distance2), :2]

    def null_flux_pool(self, state):
        """Keep direct authored sampling values beside the centroid values."""
        state = jnp.asarray(state)
        grid_flux = state[: self.grid.node_number]
        if self._fixed_design_topology.grid.direct_sample_count:
            if state.shape[0] != self.node_number:
                raise ValueError(
                    "own-node null census requires the direct sampling flux values"
                )
            return jnp.concatenate((grid_flux, state[self.physical_node_number :]))
        return grid_flux

    _null_flux_pool = null_flux_pool

    def secondary_x_point(self, state, topology):
        """Select a distinct contained saddle without repeating the topology read."""
        _axis_rows, saddles = self._fixed_design_topology.grid(
            self.null_flux_pool(state)
        )
        distance = jnp.linalg.norm(saddles[:, :2] - topology.x_point, axis=1)
        qualified = self._fixed_design_topology.contained_x_candidates(saddles) & (
            distance > self._x_qualification_distance
        )
        score = self.polarity * (saddles[:, 2] - topology.axis_flux)
        index = jnp.argmax(jnp.where(qualified, score, -jnp.inf))
        return jnp.where(jnp.any(qualified), saddles[index, :2], jnp.nan)

    def _fixed_design_read(
        self, physical, requested_class=None, private_wall_node_mask=None
    ):
        """Read topology data after admitting a centroid-nearest rescue cell."""
        initial = self._fixed_design_topology.read_qualification(
            physical,
            self.polarity,
            self.inside_material,
            requested_class,
            private_wall_node_mask,
        )
        grid_flux, _wall_flux = self._fixed_design_topology.split_flux_map(physical)
        vmap_o, _vmap_x = self._fixed_design_topology.grid(
            self._null_flux_pool(physical)
        )
        rescue_axis = self._independent_rescue_axis(vmap_o)
        _seed, material = self.connectivity_axis_seed(rescue_axis)
        result = self._fixed_design_topology.read_qualification(
            physical,
            self.polarity,
            material,
            requested_class,
            private_wall_node_mask,
        )
        masks = result.masks
        connected = result.connected
        if isinstance(masks, DomainMasks):
            masks = saddle_qualified_domains(
                masks, self._private_flux_saddle_present(result.state)
            )
            connected = connected | masks.core
        same_axis = jnp.all(jnp.equal(initial.state.axis, result.state.axis))
        admitted = result.axis_admitted & (~initial.axis_admitted | same_axis)
        return masks, result.state, connected, admitted

    @staticmethod
    def _private_flux_saddle_present(topology: TopologyState) -> jax.Array:
        """Return whether the topology read found a finite qualified saddle.

        Saddle presence, not ownership of the selected boundary, gives a
        disconnected closed component physical private-flux meaning. A cold
        diverted solve can select its limited boundary before class promotion
        while already carrying the saddle that separates its private branch.
        """
        x_point = getattr(topology, "x_point", jnp.full(2, jnp.nan))
        return jnp.all(jnp.isfinite(x_point)) & jnp.isfinite(
            getattr(topology, "x_point_flux", 0.0)
        )

    def _current(self, current) -> jax.Array:
        """Return the conductor currents one evaluation should use."""
        return self.external_current if current is None else jnp.asarray(current)

    def external(self, current=None, prescribed_current=None) -> jax.Array:
        """Return the flux map [Wb] of every conductor but the plasma.

        ``current`` drives the ordinary conductor targets.  A separate
        ``prescribed_current`` replaces the complete vector held by the
        prescribed response policy; it is never added to ``current``.
        """
        conductor = self._current(current)
        physical = jnp.r_[self.grid.external(conductor), self.wall.external(conductor)]
        external = (
            physical
            if self.sample is None
            else jnp.r_[physical, self.sample.external(conductor)]
        )
        if self.prescribed_field is None:
            if prescribed_current is not None:
                raise ValueError(
                    "prescribed_current requires a prescribed current field"
                )
            return external
        return external + self.prescribed_field.flux(prescribed_current)

    def __getattribute__(self, name: str):
        """Retain the public prescribed-current accessor without storing a target."""
        if name == "prescribed_current_field":
            return object.__getattribute__(self, "prescribed_field")
        return object.__getattribute__(self, name)

    def _connectivity_class_margin(
        self, physical, topology: TopologyState
    ) -> jax.Array:
        """Read the signed reachable-wall minus X-point flux margin."""
        if (
            self.moment_geometry is not None
            and not self._fixed_design_topology.connectivity_radius.size
        ):
            emergent = self._fixed_design_read(physical)[1]
            return jnp.where(emergent.diverted, jnp.inf, -jnp.inf)
        return self._connectivity_read(physical, topology, classify=True)[
            "class_margin"
        ]

    def _connectivity_read(
        self, physical, topology: TopologyState, *, classify, angles=None, n_ray=2
    ):
        """Return one saddle-aware boundary read for classification or masking."""
        connectivity_radius, connectivity_height, connectivity_shape = (
            self.connectivity_grid_axes()
        )
        grid_flux, wall_flux = self.topology.split_flux_map(physical)
        _vmap_o, vmap_x = self._fixed_design_topology.grid(
            self._null_flux_pool(physical)
        )
        classification_wall = jnp.concatenate(
            (topology.wall_point, topology.wall_point_flux[None])
        )
        radial_count, vertical_count = connectivity_shape
        _axis_seed, connectivity_material = self.connectivity_axis_seed(topology.axis)
        options = (
            {
                "classification_x": vmap_x,
                "classification_wall": classification_wall,
            }
            if classify
            else {}
        )
        return traced_boundary_read(
            grid_flux.reshape((radial_count, vertical_count)).T,
            connectivity_radius,
            connectivity_height,
            connectivity_material.reshape((radial_count, vertical_count)).T,
            topology.axis[0],
            topology.axis[1],
            96,
            18,
            n_ray,
            jnp.empty((0,), dtype=connectivity_radius.dtype)
            if angles is None
            else jnp.asarray(angles, dtype=connectivity_radius.dtype),
            jnp.asarray(1.0, dtype=grid_flux.dtype),
            self.wall.coordinate[:, 0],
            self.wall.coordinate[:, 1],
            wall_flux,
            **options,
            wall_unit_offsets=self.wall_unit_offsets,
            wall_unit_closed=self.wall_unit_closed,
            wall_unit_vessel=self._wall_unit_vessel,
        )

    def _carrier_shadow_read(self, physical, masks: DomainMasks, topology=None):
        """Read every wall node's flux against the admitted saddle and height band.

        Cell masks are accepted alongside the completed topology read but do
        not determine a wall flag: even an excluded-material cell can contain
        a wall node on the private side of the saddle.
        """
        if not hasattr(self, "_wall_carrier_index"):
            # Lightweight composition fixtures supply the operands directly
            # without constructing carrier geometry.
            return self._connectivity_read(physical, None, classify=False)
        _grid_flux, wall_flux = self.topology.split_flux_map(physical)
        _vmap_o, vmap_x = self._fixed_design_topology.grid(
            self._null_flux_pool(physical)
        )
        if topology is None:
            topology = self._fixed_design_read(physical)[1]
        admitted = self._fixed_design_topology.contained_x_candidates(vmap_x)
        reading = private_wall_node_read(
            wall_flux,
            self.wall.coordinate[:, 1],
            topology.axis[1],
            topology.x_point_flux,
            self.polarity,
            jnp.where(admitted[:, None], vmap_x[:, :2], jnp.nan),
        )
        return {
            **reading,
            "xset": vmap_x[:, :2],
        }

    def topology_margin(self, psi) -> jax.Array:
        """Return the emergent continuous topology margin of one flux map.

        Positive values are diverted, negative values are limited, and zero is
        the marginal wall/X-point hand-off. A selected wall extremum outside
        the X-point height band is excluded by the private-flux shadow.
        """
        physical = jnp.asarray(psi)
        _masks, topology, _connected, admitted = self._fixed_design_read(physical)
        require_qualified_axis(admitted)
        return self._connectivity_class_margin(physical, topology)

    def read(
        self, psi, requested_class=None
    ) -> tuple[DomainMasks, ForwardTopologyState]:
        """Return domain labels and an achieved saddle-aware topology read."""
        physical = jnp.asarray(psi)
        masks, topology, _connected, admitted = self._fixed_design_read(
            physical, requested_class
        )
        require_qualified_axis(admitted)
        return masks, ForwardTopologyState(
            axis=topology.axis,
            axis_flux=topology.axis_flux,
            boundary=topology.boundary,
            boundary_flux=topology.boundary_flux,
            x_point=topology.x_point,
            x_point_flux=topology.x_point_flux,
            wall_point=topology.wall_point,
            wall_point_flux=topology.wall_point_flux,
            # The legacy TopologyState.diverted leaf is intentionally not
            # forwarded: a pinned read may contain only the requested class.
            _class_margin_read=lambda: self._connectivity_class_margin(
                physical, topology
            ),
        )

    def read_with_current_moments(self, psi, requested_class=None):
        """Serve the topology request and the current-moment request from one read.

        Both requests are post-processings of the same qualification pass on the
        same state, so one read body serves them: the discrete read runs once
        and the moments are formed from the masks it returns.  A call site per
        request traces the body once per request and leaves a copy of it in the
        compiled program for each, which is the multiplicity this entry point
        exists to remove.
        """
        if self.use_linear_moments:
            raise ValueError("clipped support moments are required")
        masks, topology = self.read(psi, requested_class)
        return masks, topology, self._point_current_moments(masks)

    def shared_node_flux(self, psi) -> jax.Array:
        """Evaluate the plasma-grid flux on fixed atomic shared nodes."""
        if self.moment_geometry is None:
            raise ValueError("moment geometry is required for shared-node flux")
        grid_flux, _wall_flux = self.topology.split_flux_map(
            jnp.asarray(psi)[: self.physical_node_number]
        )
        return self.moment_geometry.shared_node_flux(grid_flux)

    def sample_node_flux(self, psi) -> jax.Array:
        """Return the direct pre-clip sample rows from one flux vector."""
        if self.moment_geometry is None:
            raise ValueError("moment geometry is required for sampling-node flux")
        if self.sample is None:
            raise ValueError("direct pre-clip sample targets are required")
        return jnp.asarray(psi)[self.physical_node_number :]

    def support_current_moments(
        self,
        profile,
        centroid_flux,
        sample_flux,
        support,
    ) -> CellCurrentMoments:
        """Evaluate every nonempty support through one moment callable."""
        if self.moment_geometry is None:
            raise ValueError("moment geometry is required for current moments")
        field = flux_field_polynomial(
            self._support_moment_stencils, centroid_flux, sample_flux
        )
        selected = field.active & (jnp.asarray(support.vertex_count) >= 3)
        moment_integrator = (
            clipped_support_current_moments
            if self._active_support_clip_mode == "chord"
            else _cell_banked_current_moments
        )
        moments = moment_integrator(
            support,
            selected,
            field,
            profile,
            cut_cell_capacity=self._cut_cell_bank_capacity,
        )
        return CellCurrentMoments(*moments)

    def support_flux_coefficients(self, centroid_flux, sample_flux) -> jax.Array:
        """Return one cell-local flux polynomial over either cell tiling."""
        coefficients = jnp.zeros(
            (self.grid.node_number, 6), dtype=jnp.asarray(centroid_flux).dtype
        )
        for stencil in self._support_moment_stencils:
            coefficients = coefficients + stencil.flux_coefficients(
                centroid_flux, sample_flux
            )
        return coefficients

    def sample_flux_field(self, centroid_flux, sample_flux, points):
        """Evaluate the own-node flux polynomial and gradient in every cell."""
        shape = points.shape[:2]
        values = jnp.zeros(shape, dtype=jnp.asarray(centroid_flux).dtype)
        radial = jnp.zeros_like(values)
        vertical = jnp.zeros_like(values)
        for stencil in self._support_moment_stencils:
            sampled = stencil.sample_flux_field(centroid_flux, sample_flux, points)
            values = values + sampled[0]
            radial = radial + sampled[1]
            vertical = vertical + sampled[2]
        return values, radial, vertical

    def coupling_current_moments(
        self, moments: CellCurrentMoments
    ) -> CellCurrentMoments:
        """Convert physical first moments to the fixed linear-basis vectors."""
        if self.moment_geometry is None:
            radial = np.asarray(moments.radial_moment)
            vertical = np.asarray(moments.vertical_moment)
            if np.any(radial != 0.0) or np.any(vertical != 0.0):
                raise ValueError(
                    "moment geometry is required for nonzero first current moments"
                )
            return CellCurrentMoments(
                moments.cell_current,
                jnp.zeros_like(moments.radial_moment),
                jnp.zeros_like(moments.vertical_moment),
            )
        second = jnp.asarray(
            self.moment_geometry.second_moment, dtype=moments.cell_current.dtype
        )
        radial_second = second[:, 0]
        vertical_second = second[:, 1]
        cross_second = second[:, 2]
        determinant = radial_second * vertical_second - cross_second**2
        radial = (
            vertical_second * moments.radial_moment
            - cross_second * moments.vertical_moment
        ) / determinant
        vertical = (
            radial_second * moments.vertical_moment
            - cross_second * moments.radial_moment
        ) / determinant
        return CellCurrentMoments(moments.cell_current, radial, vertical)

    def _support_partition(self, psi, requested_class=None):
        """Trace the profile-owned support and sampling state once."""
        if self.moment_geometry is None:
            raise ValueError("moment geometry is required for current moments")
        physical = jnp.asarray(psi)
        masks, topology, _connected, admitted = self._fixed_design_read(
            physical, requested_class
        )
        require_qualified_axis(admitted)
        if not self.use_linear_moments:
            raise ValueError("clipped support moments are required")
        sample_flux = self.sample_node_flux(psi)
        sample_psi_norm = (sample_flux - topology.axis_flux) / topology.flux_span
        profile_support = self._profile_support(
            masks, topology, physical, sample_psi_norm
        )
        masks = self._moment_support_masks(masks, profile_support)
        return masks, topology, sample_psi_norm, profile_support

    def _moment_support_masks(self, masks, profile_support):
        """Promote every curved cut support into the profile-owned partition."""
        if self._active_support_clip_mode == "chord":
            return masks
        promoted_label = jnp.where(
            profile_support.included,
            jnp.asarray(int(PlasmaDomain.CORE), dtype=masks.label.dtype),
            masks.label,
        )
        return DomainMasks(label=promoted_label, psi_norm=masks.psi_norm)

    @staticmethod
    def _vertex_level_participation(cell_vertex_count, vertex_level):
        """Select cells whose spline-authority vertices straddle its level."""
        level = jnp.asarray(vertex_level)
        slot = jnp.arange(level.shape[1])
        valid = slot[None, :] < jnp.asarray(cell_vertex_count)[:, None]
        magnitude = jnp.max(jnp.where(valid, jnp.abs(level), 0.0), axis=1)
        roundoff = 256.0 * jnp.finfo(level.dtype).eps * jnp.maximum(magnitude, 1.0)
        positive = jnp.any(valid & (level > roundoff[:, None]), axis=1)
        negative = jnp.any(valid & (level < -roundoff[:, None]), axis=1)
        near_level = jnp.any(valid & (jnp.abs(level) <= roundoff[:, None]), axis=1)
        return (positive & negative) | near_level

    def _profile_support(
        self,
        masks,
        topology,
        physical,
        sample_psi_norm,
        *,
        fixed_participation=None,
    ):
        """Return the plasma-side support for the active clip mode.

        The committed chord clip reproduces the prior committed clip:
        full atomic cells selected by the profile partition label alone.
        The opt-in exact mode traces the curved boundary with every cut
        cell participating, and its chord-cells variant replaces only the
        two named cells' geometry with that chord result. A derivative check
        may hold the discrete participation set fixed while revaluing every
        continuous spline root on that branch.
        """
        if self.moment_geometry is None:
            raise ValueError("moment geometry is required for current moments")
        atomic_mesh = self.moment_geometry.atomic_mesh
        chord_support = None
        if self._active_support_clip_mode in ("chord", "chord_cells"):
            chord_support = atomic_mesh.traced_clip(
                jnp.ones(len(atomic_mesh.node_coordinates), dtype=physical.dtype)
            ).qualify(masks.profile_participation)
            if self._active_support_clip_mode == "chord":
                return chord_support
        shared_flux = self.shared_node_flux(physical)
        inside_boundary = self.polarity * (shared_flux - topology.boundary_flux)
        flux_coefficient = self.support_flux_coefficients(
            masks.psi_norm, sample_psi_norm
        )
        inside_coefficient = -flux_coefficient
        inside_coefficient = inside_coefficient.at[:, 0].add(1.0)
        coordinate = jnp.asarray(self.grid.coordinate, dtype=masks.psi_norm.dtype)
        surface_value = masks.psi_norm[None, :]
        surface = fit_split_spline(
            coordinate[None, :, 0],
            coordinate[None, :, 1],
            surface_value,
            surface_value - 1.0,
            order=6,
            regularization=1.0e-14,
        )

        curved_level = _ExactClipLevel(
            surface,
            inside_coefficient,
            self._support_curve_centre,
            self._support_curve_scale,
        )

        cell_vertices = jnp.asarray(atomic_mesh.node_coordinates)[
            jnp.asarray(atomic_mesh.cell_nodes)
        ]
        vertex_participation = self._vertex_level_participation(
            atomic_mesh.cell_vertex_count,
            curved_level(cell_vertices),
        )
        participation = (
            masks.profile_participation | vertex_participation
            if fixed_participation is None
            else jnp.asarray(fixed_participation, dtype=bool)
        )
        traced_support = _traced_clip(
            atomic_mesh.node_coordinates,
            atomic_mesh.cell_nodes,
            atomic_mesh.cell_vertex_count,
            atomic_mesh.centroids,
            atomic_mesh.support_capacity,
            inside_boundary,
            saddle_vertex=topology.x_point,
            curve_evaluator=curved_level,
            participating_cell=participation,
            arc_tracer=_implicit_traced_level_arc,
        )
        exact_support = traced_support.qualify(participation)
        if self._active_support_clip_mode == "chord_cells":
            return _substitute_chord_cell_supports(
                exact_support,
                chord_support,
                _CHORD_REVERTED_CELLS,
                participation,
            )
        return exact_support

    @staticmethod
    def frozen_partition_usable(partition) -> jax.Array:
        """Return whether a frozen read can normalise a state at all.

        A read that admitted no finite axis leaves every normalising scalar
        undefined, so the partition it produced has no scale to revalue a
        state with: revaluing against it turns the whole current support into
        ``nan``, and that reaches both the source-normalisation divisor and
        the mask the active set records.  Refusing such a partition makes the
        reconcile re-read the trip, so the carry is taken only where it can
        reproduce what a fresh read returns.
        """
        topology = partition.topology
        return (
            jnp.isfinite(topology.axis_flux)
            & jnp.isfinite(topology.boundary_flux)
            & jnp.isfinite(topology.flux_span)
            & (jnp.abs(topology.flux_span) > 0.0)
        )

    def _partition_for_state(self, psi, frozen):
        """Revalue one state on an already-decided discrete partition."""
        topology = frozen.topology
        physical = jnp.asarray(psi)
        grid_flux, _wall_flux = self.topology.split_flux_map(physical)
        psi_norm = self.topology.normalize(
            topology.axis_flux, topology.boundary_flux, grid_flux
        )
        masks = DomainMasks(label=frozen.label, psi_norm=psi_norm)
        if not self.use_linear_moments:
            return masks, topology, None, None
        sample_flux = self.sample_node_flux(psi)
        sample_psi_norm = (sample_flux - topology.axis_flux) / topology.flux_span
        return masks, topology, sample_psi_norm, frozen.profile_support

    def _internal_on_partition(self, psi, frozen, target_current=None):
        """Return the plasma image while retaining one trip's partition."""
        partition = self._partition_for_state(psi, frozen)
        moments = self._current_moments_on_partition(psi, partition)
        if target_current is not None:
            amplitude = self.current_normalisation_amplitude(
                target_current, jnp.sum(moments.cell_current)
            )
            moments = self.scaled_current_moments(moments, amplitude)
        return self.current_moment_image(moments)

    def _current_moments_on_partition(self, psi, partition) -> CellCurrentMoments:
        """Return current moments from a topology partition and trial state."""
        del psi
        return self._partitioned_current_moments(partition)

    def _partitioned_current_moments(self, partition) -> CellCurrentMoments:
        masks, _topology, sample_psi_norm, profile_support = partition
        if not self.use_linear_moments:
            return self._point_current_moments(masks)
        moment_masks = self._moment_support_masks(masks, profile_support)
        moments = self.source.current_moments(
            moment_masks,
            self.support_current_moments,
            profile_support,
            sample_flux=sample_psi_norm,
        )
        return self.coupling_current_moments(moments)

    def _point_current_moments(self, masks) -> CellCurrentMoments:
        """Return point-current moments from an already-read domain mask."""
        current = point_route_current(
            self.source,
            self.radius,
            self.area,
            masks,
            self.cell_average_stencil,
            self.cell_average_weight,
        )
        zero = jnp.zeros_like(current)
        return CellCurrentMoments(current, zero, zero)

    def _clipped_integral_measure(self, partition) -> ClippedIntegralMeasure:
        """Build the observation measure from one already-traced partition."""
        masks, topology, sample_psi_norm, profile_support = partition
        field = flux_field_polynomial(
            self._support_moment_stencils, masks.psi_norm, sample_psi_norm
        )

        def compact_current_moments(profile, *_args):
            moment_integrator = (
                clipped_support_current_moments
                if self._active_support_clip_mode == "chord"
                else _cell_banked_current_moments
            )
            return moment_integrator(
                profile_support,
                masks.profile_participation,
                field,
                profile,
                cut_cell_capacity=self._cut_cell_bank_capacity,
            )

        profile_moments = self.source.current_moments(
            masks,
            compact_current_moments,
            profile_support,
            sample_flux=sample_psi_norm,
        )
        cell_current = jnp.where(
            masks.profile_participation, profile_moments.cell_current, 0.0
        )
        field_integrator = (
            clipped_support_field_integrals
            if self._active_support_clip_mode == "chord"
            else _cell_banked_field_integrals
        )
        field_integrals = field_integrator(
            profile_support,
            masks.core,
            field,
            self.source.core.pressure,
            self.source.boundary_pressure,
            topology.flux_span,
            cut_cell_capacity=self._cut_cell_bank_capacity,
        )
        area = jnp.where(masks.core, profile_support.area, 0.0)
        centre_radius = profile_support.centroids[:, 0]
        radial_first = jnp.where(
            masks.core, profile_support.first_area_moment[:, 0], 0.0
        )
        radial_second = jnp.where(
            masks.core, profile_support.second_area_moment[:, 0, 0], 0.0
        )
        volume = 2.0 * jnp.pi * (centre_radius * area + radial_first)
        radial_volume = (
            2.0
            * jnp.pi
            * (
                centre_radius**2 * area
                + 2.0 * centre_radius * radial_first
                + radial_second
            )
        )
        return ClippedIntegralMeasure(
            area=area,
            volume=volume,
            radial_volume=radial_volume,
            cell_current=cell_current,
            pressure_volume=field_integrals.pressure_volume,
            field_volume=field_integrals.field_volume,
            masks=masks,
        )

    def cell_current_moments(self, psi, requested_class=None) -> CellCurrentMoments:
        """Return the current and first moments driven by one trial flux."""
        if not self.use_linear_moments:
            physical = jnp.asarray(psi)
            masks, _topology, _connected, _admitted = self._fixed_design_read(
                physical, requested_class
            )
            return self._point_current_moments(masks)
        return self._partitioned_current_moments(
            self._support_partition(psi, requested_class)
        )

    @staticmethod
    def scaled_current_moments(
        moments: CellCurrentMoments, amplitude: jax.Array
    ) -> CellCurrentMoments:
        """Apply one common amplitude to every integrated current moment."""
        return CellCurrentMoments(*(amplitude * value for value in moments))

    @staticmethod
    def current_normalisation_amplitude(target_current, unscaled_current) -> jax.Array:
        """Return a guarded declared-current amplitude without clipping.

        Admissibility is established by products and magnitude comparisons
        before the division. Eager evaluations raise so an accepted state can
        never masquerade as normalised; traced evaluations return a non-finite
        amplitude which the solver rejects rather than clipping to a bound.
        """
        target = jnp.asarray(target_current)
        unscaled = jnp.asarray(unscaled_current, dtype=target.dtype)
        magnitude = jnp.abs(unscaled)
        lower, upper = SCALAR_CURRENT_AMPLITUDE_BAND
        admissible = (
            jnp.isfinite(target)
            & jnp.isfinite(unscaled)
            & (target * unscaled > 0.0)
            & (jnp.abs(target) >= lower * magnitude)
            & (jnp.abs(target) <= upper * magnitude)
        )
        safe_unscaled = jnp.where(admissible, unscaled, jnp.ones_like(unscaled))
        amplitude = jnp.where(admissible, target / safe_unscaled, jnp.nan)
        # The admissibility flag can reduce to a concrete value while an
        # operand is still traced, so the refusal is decided from the operands
        # rather than from the flag: a traced operand takes the non-finite
        # amplitude the solver rejects, and only a fully concrete call raises.
        concrete = not any(
            isinstance(value, jax.core.Tracer) for value in (target, unscaled)
        )
        if concrete and not bool(admissible):
            target_value = float(target)
            unscaled_value = float(unscaled)
            if not np.isfinite(target_value) or not np.isfinite(unscaled_value):
                attempted = float("nan")
            elif unscaled_value == 0.0:
                attempted = float("inf")
            else:
                attempted = target_value / unscaled_value
            raise CurrentNormalisationError(attempted)
        return amplitude

    def normalised_current_moments(
        self, psi, target_current, requested_class=None
    ) -> tuple[CellCurrentMoments, jax.Array]:
        """Return exact clipped moments and their declared-current amplitude."""
        moments = self.cell_current_moments(psi, requested_class)
        amplitude = self.current_normalisation_amplitude(
            target_current, jnp.sum(moments.cell_current)
        )
        return self.scaled_current_moments(moments, amplitude), amplitude

    def current_moments_and_observation(self, psi, requested_class=None):
        """Return current moments and observations from one traced partition."""
        partition = self._support_partition(psi, requested_class)
        return (
            self._partitioned_current_moments(partition),
            self._clipped_integral_measure(partition),
            partition[0],
            partition[1],
        )

    def normalised_current_moments_and_observation(
        self, psi, target_current, requested_class=None
    ):
        """Return one clipped partition, its scaled moments, and amplitude."""
        partition = self._support_partition(psi, requested_class)
        moments = self._partitioned_current_moments(partition)
        amplitude = self.current_normalisation_amplitude(
            target_current, jnp.sum(moments.cell_current)
        )
        return (
            self.scaled_current_moments(moments, amplitude),
            self._clipped_integral_measure(partition).with_current_amplitude(amplitude),
            partition[0],
            partition[1],
            amplitude,
        )

    def current_domain_masks(self, psi, requested_class=None) -> DomainMasks:
        """Return the achieved saddle-aware domain labels."""

        masks, _topology = self.read(psi, requested_class)
        return masks

    def residual_shadow_mask(
        self, psi, requested_class=None, previous_shadow=None
    ) -> jax.Array:
        """Return the composed flood and private-wall residual exclusion."""

        flood_shadow, wall_shadow = self.residual_shadow_components(
            psi, requested_class, previous_shadow
        )
        direct_sample_shadow = jnp.zeros(
            self.node_number - self.physical_node_number, dtype=bool
        )
        return jnp.concatenate((flood_shadow, wall_shadow, direct_sample_shadow))

    def residual_shadow_components(
        self, psi, requested_class=None, previous_shadow=None
    ) -> tuple[jax.Array, jax.Array]:
        """Return independent interior-flood and private-wall shadow components."""

        physical = jnp.asarray(psi)
        previous_wall_shadow = self._previous_wall_shadow(previous_shadow)
        if previous_wall_shadow is None:
            masks, topology, _connected, _admitted = self._fixed_design_read(
                physical, requested_class
            )
        else:
            masks, topology, _connected, _admitted = self._fixed_design_read(
                physical,
                requested_class,
                private_wall_node_mask=previous_wall_shadow,
            )
        return self._residual_shadow_components_from_read(physical, masks, topology)

    def _previous_wall_shadow(self, previous_shadow):
        """Return the prior iterate's wall mask, or no mask on a cold start.

        A cold start has no independently established private-wall partition,
        so its first topology read remains unmasked rather than deriving a
        circular mask from the boundary it is choosing.  The first promoted
        residual shadow then supplies the wall evidence to every later read.
        """
        if previous_shadow is None:
            return None
        return jnp.asarray(previous_shadow, dtype=bool)[
            self.grid.node_number : self.physical_node_number
        ]

    def _residual_shadow_components_from_read(self, physical, masks, topology):
        """Build residual shadows from one already-completed topology read.

        A read with no finite qualified saddle has no private-flux region:
        every physical grid carrier participates in the residual even if the
        connectivity flood provisionally split wall-cut cells from the axis
        component. A finite saddle retains the private shadow even while a
        cold diverted read still selects its limited boundary before promotion.
        """
        masks = saddle_qualified_domains(
            masks, self._private_flux_saddle_present(topology)
        )
        reading = self._carrier_shadow_read(physical, masks, topology)
        return masks.private_flux, reading["private_wall_node_mask"]

    def _frozen_topology_partition(
        self, psi, requested_class=None, previous_shadow=None
    ):
        """Read all discrete topology state once for an active-set boundary."""
        if self.use_linear_moments and self.moment_geometry is None:
            raise ValueError("linear moments require moment geometry")
        physical = jnp.asarray(psi)
        previous_wall_shadow = self._previous_wall_shadow(previous_shadow)
        if previous_wall_shadow is None:
            masks, topology, _connected, _admitted = self._fixed_design_read(
                physical, requested_class
            )
        else:
            masks, topology, _connected, _admitted = self._fixed_design_read(
                physical,
                requested_class,
                private_wall_node_mask=previous_wall_shadow,
            )
        flood_shadow, wall_shadow = self._residual_shadow_components_from_read(
            physical, masks, topology
        )
        direct_sample_shadow = jnp.zeros(
            self.node_number - self.physical_node_number, dtype=bool
        )
        sample_flux = self.sample_node_flux(psi) if self.use_linear_moments else None
        sample_psi_norm = (
            (sample_flux - topology.axis_flux) / topology.flux_span
            if self.use_linear_moments
            else None
        )
        profile_support = (
            self._profile_support(masks, topology, physical, sample_psi_norm)
            if self.use_linear_moments
            else None
        )
        if self.use_linear_moments:
            masks = self._moment_support_masks(masks, profile_support)
        return _FrozenTopologyPartition(
            label=masks.label,
            topology=topology,
            profile_support=profile_support,
            residual_shadow=jnp.concatenate(
                (flood_shadow, wall_shadow, direct_sample_shadow)
            ),
        )

    def cell_current(self, psi, requested_class=None, target_current=None) -> jax.Array:
        """Return the per-cell plasma current [A] a trial flux drives."""
        if target_current is None:
            moments = self.cell_current_moments(psi, requested_class)
        else:
            moments, _amplitude = self.normalised_current_moments(
                psi, target_current, requested_class
            )
        return moments.cell_current

    def internal(self, psi, requested_class=None, target_current=None) -> jax.Array:
        """Return the flux map [Wb] generated by the plasma current."""
        if target_current is None:
            moments = self.cell_current_moments(psi, requested_class)
        else:
            moments, _amplitude = self.normalised_current_moments(
                psi, target_current, requested_class
            )
        return self.current_moment_image(moments)

    def profile_component_image(
        self,
        psi,
        *,
        component: str,
        amplitude,
        requested_class=None,
        target_current=None,
    ) -> jax.Array:
        """Return one profile component's flux-image amplitude tangent.

        The source evaluator and coefficient order stay fixed.  The JVP varies
        only the selected physical normalisation, so current normalisation and
        every downstream moment operation contribute their exact derivative.
        """
        if component not in ("pressure_gradient", "ff_prime"):
            raise ValueError("unknown profile-amplitude component")
        field = "p_prime" if component == "pressure_gradient" else "ff_prime"
        function = getattr(self.source.core, field)
        if not isinstance(function, PolynomialFluxFunction):
            raise TypeError(
                "profile component tangents require PolynomialFluxFunction "
                "coefficient arguments"
            )

        def image(scale):
            varied_function = PolynomialFluxFunction.tree_unflatten(
                None,
                (
                    function.coefficients,
                    function.normalisation * (1.0 + scale),
                ),
            )
            core = object.__new__(type(self.source.core))
            for name, value in self.source.core.__dict__.items():
                object.__setattr__(core, name, value)
            object.__setattr__(core, field, varied_function)
            source = object.__new__(type(self.source))
            for name, value in self.source.__dict__.items():
                object.__setattr__(source, name, value)
            object.__setattr__(source, "core", core)
            active = object.__new__(type(self))
            active.__dict__ = self.__dict__.copy()
            active.source = source
            return active.internal(psi, requested_class, target_current)

        zero = jnp.asarray(0.0, dtype=function.normalisation.dtype)
        # The required normalisation is one scalar per source, and the image is
        # formed about that scalar, so the perturbation is read at the primal's
        # own shape: a compensator hands its amplitude in as a length-one row.
        # A wider amplitude is not a perturbation this tangent can carry and
        # fails loudly here rather than returning a mis-shaped field.
        _base, tangent = jax.jvp(
            image, (zero,), (jnp.reshape(jnp.asarray(amplitude), zero.shape),)
        )
        return tangent

    def current_moment_image(self, moments: CellCurrentMoments) -> jax.Array:
        """Return flux from an explicitly supplied cell-current moment image."""
        physical = jnp.r_[self.grid.internal(moments), self.wall.internal(moments)]
        if self.sample is None:
            return physical
        return jnp.r_[physical, self.sample.internal(moments)]

    def grid_poloidal_field(
        self,
        psi,
        *,
        requested_class=None,
        target_current=None,
        prescribed_current=None,
    ) -> PoloidalField:
        """Return the exact Biot field imaged once on every operator-grid node.

        Interaction matrices are operator state; only conductor currents and
        the plasma cell-current moments vary between evaluations.  No flux
        gradient or Biot kernel is evaluated on this path.
        """
        if self.prescribed_field is None:
            raise ValueError("operator-grid field imaging requires a prescribed field")
        if target_current is None:
            moments = self.cell_current_moments(psi, requested_class)
        else:
            moments, _amplitude = self.normalised_current_moments(
                psi, target_current, requested_class
            )
        field = self.prescribed_field.poloidal_field(moments, prescribed_current)
        # A prescribed carrier may include wall targets after the grid prefix.
        count = self.grid.node_number
        return PoloidalField(field.radial[:count], field.vertical[:count])

    def interpolate_grid_poloidal_field(
        self, contour, grid_field: PoloidalField
    ) -> PoloidalField:
        """Interpolate an imaged grid field to one boundary contour."""
        points = jnp.asarray(contour, dtype=jnp.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("boundary contour must have shape (points, 2)")
        expected = (self.grid.node_number,)
        if (
            tuple(jnp.shape(grid_field.radial)) != expected
            or tuple(jnp.shape(grid_field.vertical)) != expected
        ):
            raise ValueError("grid field must carry one value per operator node")
        mesh = StencilMesh(
            np.asarray(self.grid.coordinate),
            np.asarray(self.grid.null.stencil),
            np.asarray(self.area),
        )
        return PoloidalField(
            mesh.sample_shared_field(points, grid_field.radial),
            mesh.sample_shared_field(points, grid_field.vertical),
        )

    def boundary_poloidal_field(
        self,
        psi,
        contour,
        *,
        requested_class=None,
        target_current=None,
        prescribed_current=None,
    ) -> PoloidalField:
        """Image the exact grid field and interpolate it to a boundary contour."""
        grid_field = self.grid_poloidal_field(
            psi,
            requested_class=requested_class,
            target_current=target_current,
            prescribed_current=prescribed_current,
        )
        return self.interpolate_grid_poloidal_field(contour, grid_field)

    def __call__(
        self,
        psi,
        current=None,
        requested_class=None,
        target_current=None,
        prescribed_current=None,
    ) -> jax.Array:
        """Return the total poloidal flux [Wb] one write-then-read cycle gives."""
        mapped = self.external(current, prescribed_current) + self.internal(
            psi, requested_class, target_current
        )
        return self._exclude_shadow_residual(psi, mapped, requested_class)

    def _exclude_shadow_residual(
        self, psi, mapped, requested_class=None, shadow=None
    ) -> jax.Array:
        """Copy trial flux through cells excluded from the residual domain."""

        if shadow is None:
            shadow = self.residual_shadow_mask(psi, requested_class)
        return jnp.where(shadow, psi, mapped)

    def residual(
        self,
        psi,
        current=None,
        requested_class=None,
        target_current=None,
        prescribed_current=None,
    ) -> jax.Array:
        """Return the free-boundary flux residual of a trial flux map."""
        return psi - self(
            psi,
            current,
            requested_class,
            target_current,
            prescribed_current,
        )

    def flux_map(
        self,
        current=None,
        requested_class=None,
        target_current=None,
        prescribed_current=None,
    ) -> Callable[[jax.Array], jax.Array]:
        """Return the fixed-point map ``psi -> g(psi)`` at one conductor state.

        The external contribution is evaluated once and captured, so a
        fixed-point ladder pays for the plasma coupling alone.
        """
        external = self.external(current, prescribed_current)

        traced = self.traced_flux_map(requested_class, target_current)

        def mapped(psi: jax.Array) -> jax.Array:
            """Return the free-boundary flux map of one trial flux."""
            return traced(psi, external, self, target_current)

        return mapped

    def traced_flux_map(
        self,
        requested_class=None,
        target_current=None,
    ) -> Callable[[jax.Array, jax.Array], jax.Array]:
        """Return a fixed-point map taking the exterior flux as traced data."""

        def mapped(
            psi: jax.Array,
            external: jax.Array,
            operator: ForwardFluxOperator | None = None,
            target_value=None,
        ) -> jax.Array:
            """Return one map evaluation at an explicitly supplied exterior."""
            active = self if operator is None else operator
            active_target = (
                (target_current if target_value is None else target_value)
                if target_current is not None
                else None
            )
            return active._physical_flux_image(
                psi, external, requested_class, active_target
            )

        return mapped

    def flux_map_with_shadow(
        self,
        current=None,
        requested_class=None,
        target_current=None,
        prescribed_current=None,
    ) -> Callable[[jax.Array, jax.Array], jax.Array]:
        """Return a fixed-point map evaluated with one promoted shadow mask."""
        external = self.external(current, prescribed_current)

        traced = self.traced_flux_map_with_shadow(requested_class, target_current)

        def mapped(psi: jax.Array, shadow: jax.Array) -> jax.Array:
            return traced(psi, shadow, external, self, target_current)

        partition_read = getattr(traced, "_read_frozen_partition", None)
        partitioned_map = getattr(traced, "_map_frozen_partition", None)
        partition_shadow = getattr(traced, "_frozen_partition_shadow", None)
        if partition_read is not None:
            mapped._read_frozen_partition = lambda psi, previous_shadow=None: (
                partition_read(psi, previous_shadow, external, self)
            )
            mapped._map_frozen_partition = lambda psi, partition: partitioned_map(
                psi, partition, external, self
            )
            mapped._frozen_partition_shadow = partition_shadow

        return mapped

    def traced_flux_map_with_shadow(
        self,
        requested_class=None,
        target_current=None,
    ) -> Callable[[jax.Array, jax.Array, jax.Array], jax.Array]:
        """Return the physical update with a separately carried residual shadow.

        Shadow membership controls residual qualification and topology reads;
        it does not prescribe field values. The field extension is imaged from
        the same booked current as every other node.
        """

        def mapped(
            psi: jax.Array,
            shadow: jax.Array,
            external: jax.Array,
            operator: ForwardFluxOperator | None = None,
            target_value=None,
        ) -> jax.Array:
            active = self if operator is None else operator
            active_target = (
                (target_current if target_value is None else target_value)
                if target_current is not None
                else None
            )
            return active._physical_flux_image(
                psi, external, requested_class, active_target
            )

        if target_current is None and (
            not self.use_linear_moments or self.moment_geometry is not None
        ):

            def read_partition(
                psi,
                previous_shadow=None,
                _external=None,
                operator=None,
                _target_value=None,
            ):
                active = self if operator is None else operator
                return active._frozen_topology_partition(
                    psi, requested_class, previous_shadow
                )

            def map_partition(
                psi, partition, external, operator=None, _target_value=None
            ):
                active = self if operator is None else operator
                return active._physical_flux_image(
                    psi,
                    external,
                    requested_class,
                    target_current,
                    partition,
                )

            mapped._read_frozen_partition = read_partition
            mapped._map_frozen_partition = map_partition
            mapped._frozen_partition_shadow = lambda partition: (
                partition.residual_shadow
            )
            mapped._frozen_partition_usable = self.frozen_partition_usable

        return mapped

    def _physical_flux_image(
        self, psi, external, requested_class=None, target_current=None, partition=None
    ) -> jax.Array:
        """Image all nodes without altering the current-support partition.

        A residual shadow removes an equation from the public residual; the
        solve's extension equations instead require flux equal to its physical
        image. Passing an empty exclusion to the shared map keeps those nodes
        free of seed values while preserving the partition that books current.
        """
        return gs.apply(
            psi,
            external,
            self,
            requested_class,
            target_current,
            jnp.zeros_like(psi, dtype=bool),
            partition,
        )
