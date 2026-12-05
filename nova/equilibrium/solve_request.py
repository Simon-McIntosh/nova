"""Typed public inputs and provenance for one forward equilibrium solve."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import os
from pathlib import Path
import socket
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from nova import __version__ as NOVA_VERSION
from nova.equilibrium.solve import SolvePolicy

if TYPE_CHECKING:
    import jax

    from nova.equilibrium.constraint import (
        ConstraintPair,
        ConstraintRecord,
        VerticalPositionPin,
    )
    from nova.equilibrium.forward import ForwardEquilibrium
    from nova.equilibrium.forward_operator import ForwardTopologyState
    from nova.equilibrium.observation import ConstraintPinSet
    from nova.equilibrium.source import ForwardSource

SolveRoute = Literal[
    "host",
    "host_krylov",
    "picard",
    "anderson",
    "newton_krylov",
    "reduced_newton",
]
SupportClipMode = Literal["chord", "exact", "chord_cells"]
JsonScalar = str | int | float | bool | None


def _evaluate_sampled_flux_function(
    coordinate,
    values,
    edge_width,
    lower_slope,
    upper_slope,
    lower_edge_increment,
    upper_edge_increment,
    psi_norm,
):
    """Evaluate a sampled flux function from its already-derived edge data.

    This is the zero-edge form: above the last coordinate a quintic end cap
    preserves the last value and slope and reaches zero one edge interval
    later, which is the profile of a source that vanishes at the separatrix.
    """
    grid = coordinate
    samples = values
    evaluation_coordinate = jnp.asarray(psi_norm)
    interior = jnp.interp(evaluation_coordinate, grid, samples)
    below = evaluation_coordinate < grid[0]
    edge_value = jnp.where(below, samples[0], samples[-1])
    del lower_slope, upper_slope
    outward_increment = jnp.where(below, -lower_edge_increment, upper_edge_increment)
    outward_distance = jnp.where(
        below,
        grid[0] - evaluation_coordinate,
        evaluation_coordinate - grid[-1],
    )
    parameter = jnp.clip(outward_distance / edge_width, 0.0, 1.0)
    parameter_cubed = parameter * parameter * parameter
    value_basis = 1.0 + parameter_cubed * (-10.0 + parameter * (15.0 - 6.0 * parameter))
    slope_basis = parameter + parameter_cubed * (
        -6.0 + parameter * (8.0 - 3.0 * parameter)
    )
    exterior = value_basis * edge_value + slope_basis * outward_increment
    result = jnp.where(
        (evaluation_coordinate >= grid[0]) & (evaluation_coordinate <= grid[-1]),
        interior,
        exterior,
    )
    return jnp.where(below, samples[0], result)


def _evaluate_finite_edge_sampled_flux_function(
    coordinate,
    values,
    edge_width,
    lower_slope,
    upper_slope,
    lower_edge_increment,
    upper_edge_increment,
    upper_cap_width,
    upper_edge_target,
    psi_norm,
):
    """Evaluate a sampled flux function that supplies its own boundary value.

    Above the last coordinate the exterior is the quintic Hermite bridge from
    the last sample, carrying its value and slope, to ``upper_edge_target`` at
    ``psi_norm == 1``.  The bridge's slope at the boundary is zero, so the
    function holds the supplied value beyond it.  Below the first coordinate
    the value still holds constant toward the magnetic axis.
    """
    grid = coordinate
    samples = values
    evaluation_coordinate = jnp.asarray(psi_norm)
    interior = jnp.interp(evaluation_coordinate, grid, samples)
    below = evaluation_coordinate < grid[0]
    edge_value = jnp.where(below, samples[0], samples[-1])
    del lower_slope, upper_slope
    outward_increment = jnp.where(below, -lower_edge_increment, upper_edge_increment)
    outward_distance = jnp.where(
        below,
        grid[0] - evaluation_coordinate,
        evaluation_coordinate - grid[-1],
    )
    outward_width = jnp.where(below, edge_width, upper_cap_width)
    parameter = jnp.clip(outward_distance / outward_width, 0.0, 1.0)
    parameter_cubed = parameter * parameter * parameter
    value_basis = 1.0 + parameter_cubed * (-10.0 + parameter * (15.0 - 6.0 * parameter))
    slope_basis = parameter + parameter_cubed * (
        -6.0 + parameter * (8.0 - 3.0 * parameter)
    )
    target_basis = parameter_cubed * (10.0 + parameter * (-15.0 + 6.0 * parameter))
    edge_target = jnp.where(below, 0.0, upper_edge_target)
    exterior = (
        value_basis * edge_value
        + slope_basis * outward_increment
        + target_basis * edge_target
    )
    result = jnp.where(
        (evaluation_coordinate >= grid[0]) & (evaluation_coordinate <= grid[-1]),
        interior,
        exterior,
    )
    return jnp.where(below, samples[0], result)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class SampledFluxFunction:
    """A member-varying flux function carried entirely by array leaves.

    Values interpolate on a strictly increasing normalized-flux coordinate.
    Below the first coordinate, values hold constant toward the magnetic axis.
    Above the last coordinate the outer form is chosen at construction.

    The zero-edge form (``edge_value=None``, the default) is a quintic end cap
    that preserves the cap value and slope and then reaches zero one edge
    interval away, the profile of a source that vanishes at the separatrix.
    The finite-edge form takes the boundary value the profile supplies at
    ``psi_norm == 1`` and bridges to it from the last sample with the same
    quintic, so the function returns that value at the boundary, holds it
    beyond, and stays continuous in value and slope with the interior
    samples.  It requires samples that end inside ``psi_norm == 1``, because a
    table that reaches the boundary already carries a value there.

    Both forms are the array-owned equivalent of a closure around
    ``jnp.interp`` and can be stacked without closing any member's table into
    a compiled program.
    """

    coordinate: object
    values: object
    edge_value: object | None = None
    edge_width: object = field(init=False)
    lower_slope: object = field(init=False)
    upper_slope: object = field(init=False)
    lower_edge_increment: object = field(init=False)
    upper_edge_increment: object = field(init=False)
    upper_cap_width: object = field(init=False)
    upper_edge_target: object = field(init=False)
    has_finite_edge: bool = field(init=False)

    def __post_init__(self) -> None:
        coordinate = np.asarray(self.coordinate, dtype=np.float64)
        values = np.asarray(self.values, dtype=np.float64)
        if coordinate.ndim != 1 or coordinate.size < 2:
            raise ValueError("sampled flux coordinate needs at least two points")
        if values.shape != coordinate.shape:
            raise ValueError("sampled flux values must match their coordinate")
        if not np.all(np.diff(coordinate) > 0.0):
            raise ValueError("sampled flux coordinate must increase strictly")
        grid = jnp.asarray(coordinate)
        samples = jnp.asarray(values)
        edge_width = grid[1] - grid[0]
        lower_slope = (samples[1] - samples[0]) / edge_width
        upper_slope = (samples[-1] - samples[-2]) / edge_width
        object.__setattr__(self, "coordinate", grid)
        object.__setattr__(self, "values", samples)
        object.__setattr__(self, "edge_width", edge_width)
        object.__setattr__(self, "lower_slope", lower_slope)
        object.__setattr__(self, "upper_slope", upper_slope)
        object.__setattr__(self, "lower_edge_increment", edge_width * lower_slope)
        object.__setattr__(self, "upper_edge_increment", edge_width * upper_slope)
        if self.edge_value is None:
            object.__setattr__(self, "has_finite_edge", False)
            object.__setattr__(self, "upper_cap_width", edge_width)
            object.__setattr__(
                self, "upper_edge_target", jnp.zeros((), dtype=grid.dtype)
            )
            return
        target = float(np.asarray(self.edge_value, dtype=np.float64))
        if not np.isfinite(target):
            raise ValueError("finite edge value must be finite")
        if coordinate[-1] >= 1.0:
            raise ValueError(
                "finite edge value requires samples ending inside psi_norm=1"
            )
        upper_cap_width = jnp.asarray(1.0 - coordinate[-1])
        object.__setattr__(self, "has_finite_edge", True)
        object.__setattr__(self, "upper_cap_width", upper_cap_width)
        object.__setattr__(self, "upper_edge_target", jnp.asarray(target))

    def __call__(self, psi_norm):
        """Evaluate the interpolant, constant core hold and outer boundary form."""
        if self.has_finite_edge:
            return _evaluate_finite_edge_sampled_flux_function(
                self.coordinate,
                self.values,
                self.edge_width,
                self.lower_slope,
                self.upper_slope,
                self.lower_edge_increment,
                self.upper_edge_increment,
                self.upper_cap_width,
                self.upper_edge_target,
                psi_norm,
            )
        return _evaluate_sampled_flux_function(
            self.coordinate,
            self.values,
            self.edge_width,
            self.lower_slope,
            self.upper_slope,
            self.lower_edge_increment,
            self.upper_edge_increment,
            psi_norm,
        )

    def tree_flatten(self):
        """Return profile tables and precomputed edge data as dynamic leaves."""
        if self.has_finite_edge:
            return (
                self.coordinate,
                self.values,
                self.edge_width,
                self.lower_slope,
                self.upper_slope,
                self.lower_edge_increment,
                self.upper_edge_increment,
                self.upper_cap_width,
                self.upper_edge_target,
            ), (True,)
        return (
            self.coordinate,
            self.values,
            self.edge_width,
            self.lower_slope,
            self.upper_slope,
            self.lower_edge_increment,
            self.upper_edge_increment,
        ), (False,)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Rebuild without asking NumPy to inspect traced member arrays."""
        (has_finite_edge,) = aux_data
        instance = object.__new__(cls)
        object.__setattr__(instance, "coordinate", children[0])
        object.__setattr__(instance, "values", children[1])
        object.__setattr__(instance, "edge_width", children[2])
        object.__setattr__(instance, "lower_slope", children[3])
        object.__setattr__(instance, "upper_slope", children[4])
        object.__setattr__(instance, "lower_edge_increment", children[5])
        object.__setattr__(instance, "upper_edge_increment", children[6])
        object.__setattr__(instance, "has_finite_edge", has_finite_edge)
        if has_finite_edge:
            object.__setattr__(instance, "upper_cap_width", children[7])
            object.__setattr__(instance, "upper_edge_target", children[8])
            object.__setattr__(instance, "edge_value", children[8])
        else:
            object.__setattr__(instance, "upper_cap_width", children[2])
            object.__setattr__(instance, "upper_edge_target", jnp.zeros(()))
            object.__setattr__(instance, "edge_value", None)
        return instance


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, slots=True)
class ForwardSolveMemberData:
    """Per-member solve inputs that gain a leading batch axis together."""

    seed_state: object
    target_current: object | None = None
    current: object | None = None
    prescribed_current: object | None = None

    def tree_flatten(self):
        """Return every numerical solve input as a dynamic leaf."""
        return (
            self.seed_state,
            self.target_current,
            self.current,
            self.prescribed_current,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


def default_forward_compilation_cache_root() -> Path:
    """Return the shared, per-host root that keeps forward compiled programs.

    The root defaults to ``~/.cache/nova/forward-compilation-cache`` on the
    shared home filesystem, so a build written by one SLURM allocation survives
    for the next allocation that lands on the same host.  An explicit
    ``NOVA_FORWARD_COMPILATION_CACHE_ROOT`` replaces that base directory for a
    launch that must name its own location; the user and host keys still sit
    below it.

    Isolation and keying.  The root is scoped per user and per host
    (``user-<uid>/host-<hostname>``).  Host keying is what separates builds: a
    cache written by one node is never read by another node, so a
    machine-specific build cannot leak across nodes, and allocations on
    different nodes never write the same file.  Allocations on the same node
    share one subtree and are serialised by JAX's own cache entry lock; JAX
    writes an entry as a plain open+write under that lock, so this layout does
    not rely on the atomic no-clobber create that GPFS does not provide.
    Architecture keying is carried below this root: the persistent cache
    configuration appends ``nova/jax-compilation/runtime-<hash>`` where the
    hash covers the jax/jaxlib versions, backend platform and version, the x64
    flag, and the device topology, so a build for one runtime is never read by
    another.

    The base deliberately sits under ``~/.cache`` rather than ``~/.local``:
    the shared filesystem carries the per-user data tree with its setgid group
    inherited down the hierarchy, and that group has no name in the cluster's
    name service.  JAX's cache runtime resolves every cached file's group
    through ``grp.getgrgid`` while evicting, and a group that cannot be
    resolved aborts the write of every entry after the first, so a root inside
    that tree would silently stop persisting compiles.  ``~/.cache`` is not
    setgid; files written beneath it carry the user's own resolvable group.

    TMPDIR is deliberately not consulted: every SLURM step on this cluster sets
    TMPDIR onto the node-local filesystem, so a TMPDIR-derived root dies with
    the allocation and no job banks a compile for its successor.
    """

    override = os.environ.get("NOVA_FORWARD_COMPILATION_CACHE_ROOT")
    if override:
        base = Path(override)
    else:
        base = Path.home() / ".cache" / "nova" / "forward-compilation-cache"
    return base.expanduser() / f"user-{os.getuid()}" / f"host-{socket.gethostname()}"


@dataclass(frozen=True, slots=True)
class TopologyPolicy:
    """Capacities and numerical tolerances of a total-field topology read.

    Capacities determine array shapes. Tolerances are relative to local field
    and geometry scales, so changing flux units does not change admission.
    The normal-form radius is physical metres. Its pitch floor defaults to 1.5;
    zero disables that floor for a fixed physical support measurement.
    """

    null_capacity: int = 16
    fragment_capacity: int = 2
    polish_iterations: int = 12
    hessian_tolerance: float = 1.0e-10
    position_tolerance: float = 1.0e-10
    edge_tolerance: float = 1.0e-12
    normal_form_radius: float = 0.0
    normal_form_pitch_floor: float = 1.5

    def __post_init__(self) -> None:
        for name in ("null_capacity", "fragment_capacity", "polish_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("hessian_tolerance", "position_tolerance", "edge_tolerance"):
            value = getattr(self, name)
            if not isinstance(value, jax.core.Tracer) and (
                not np.isfinite(value) or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")

        for name in ("normal_form_radius", "normal_form_pitch_floor"):
            value = getattr(self, name)
            if not isinstance(value, jax.core.Tracer) and (
                not np.isfinite(value) or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")

    def tree_flatten(self):
        """Keep numerical tolerances traced and array capacities static."""
        return (
            (
                self.hessian_tolerance,
                self.position_tolerance,
                self.edge_tolerance,
                self.normal_form_radius,
                self.normal_form_pitch_floor,
            ),
            (self.null_capacity, self.fragment_capacity, self.polish_iterations),
        )

    @classmethod
    def tree_unflatten(cls, metadata, leaves):
        """Reconstruct abstract JAX stages without host scalar validation."""
        result = object.__new__(cls)
        names = (
            "null_capacity",
            "fragment_capacity",
            "polish_iterations",
            "hessian_tolerance",
            "position_tolerance",
            "edge_tolerance",
            "normal_form_radius",
            "normal_form_pitch_floor",
        )
        for name, value in zip(names, (*metadata, *leaves), strict=True):
            object.__setattr__(result, name, value)
        return result


jax.tree_util.register_pytree_node_class(TopologyPolicy)


@dataclass(frozen=True, slots=True)
class ForwardSolvePolicy:
    """Every resolved numerical and acceptance choice for a forward solve."""

    route: SolveRoute = "newton_krylov"
    newton_steps: int = 10
    gmres_iterations: int = 30
    warmup: int = 0
    relaxation: float = 0.5
    step_cap: float = 10.0
    active_set_steps: int = 16
    kernel_tolerance: float = 1.0e-8
    qualification_tolerance: float = 1.0e-10
    current_pin: bool = True
    settled_exit: bool = True
    own_mask_acceptance: bool = True
    continuation: bool = True
    best_iterate_retention: bool = True
    stagnation_stop: bool = True
    exact_kernels: bool = True
    cached_machine: bool = True
    compilation_cache: bool = True
    topology: TopologyPolicy = field(default_factory=TopologyPolicy)
    solve: SolvePolicy = field(default_factory=SolvePolicy)

    def __post_init__(self) -> None:
        """Reject policies that cannot name a bounded numerical solve."""

        if isinstance(self.topology, Mapping):
            object.__setattr__(self, "topology", TopologyPolicy(**dict(self.topology)))
        elif not isinstance(self.topology, TopologyPolicy):
            raise TypeError("topology must be a TopologyPolicy")

        if isinstance(self.solve, Mapping):
            object.__setattr__(self, "solve", SolvePolicy(**dict(self.solve)))
        elif not isinstance(self.solve, SolvePolicy):
            raise TypeError("solve must be a SolvePolicy")

        if self.route not in {
            "host",
            "host_krylov",
            "picard",
            "anderson",
            "newton_krylov",
            "reduced_newton",
        }:
            raise ValueError(f"unknown forward solve route {self.route!r}")
        for name in (
            "newton_steps",
            "gmres_iterations",
            "active_set_steps",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive")
        if self.warmup < 0:
            raise ValueError("warmup cannot be negative")
        for name in (
            "relaxation",
            "step_cap",
            "kernel_tolerance",
            "qualification_tolerance",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-native policy block written into receipts."""

        return asdict(self)

    def kernel_options(self) -> dict[str, JsonScalar]:
        """Translate this policy into the selected route's public keywords."""

        if self.route == "newton_krylov":
            return {
                "newton_steps": self.newton_steps,
                "gmres_iterations": self.gmres_iterations,
                "warmup": self.warmup,
                "relaxation": self.relaxation,
                "step_cap": self.step_cap,
                "active_set_steps": self.active_set_steps,
                "convergence_tolerance": self.kernel_tolerance,
                "stop_on_active_set_stagnation": self.stagnation_stop,
                "stop_on_active_set_settlement": self.settled_exit,
                "retain_outer_best_iterate": self.best_iterate_retention,
                "continue_newton_trajectory": self.continuation,
                "continue_globalization_state": self.continuation,
                "own_mask_acceptance": self.own_mask_acceptance,
            }
        if self.route == "reduced_newton":
            return {
                "newton_steps": self.newton_steps,
                "active_set_steps": self.active_set_steps,
                "tolerance": self.kernel_tolerance,
            }
        if self.route in {"picard", "anderson"}:
            options: dict[str, JsonScalar] = {
                "evaluations": self.newton_steps,
                "relaxation": self.relaxation,
            }
            if self.route == "anderson":
                options.update(warmup=self.warmup, step_cap=self.step_cap)
            return options
        if self.route == "host":
            return {
                "evaluations": self.newton_steps,
                "relaxation": self.relaxation,
                "tolerance": self.kernel_tolerance,
            }
        if self.route == "host_krylov":
            return {}
        raise ValueError(f"unknown forward solve route {self.route!r}")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ForwardSolvePolicy:
        """Restore a policy while refusing missing or additional fields."""

        expected = {item.name for item in fields(cls)}
        received = set(payload)
        if received != expected:
            missing = sorted(expected - received)
            extra = sorted(received - expected)
            raise ValueError(
                f"forward solve policy fields differ; missing={missing}, extra={extra}"
            )
        restored = dict(payload)
        topology = restored["topology"]
        if not isinstance(topology, Mapping):
            raise TypeError("topology policy must be a mapping")
        restored["topology"] = TopologyPolicy(**dict(topology))
        solver = restored["solve"]
        if not isinstance(solver, Mapping):
            raise TypeError("solve policy must be a mapping")
        restored["solve"] = SolvePolicy(**dict(solver))
        return cls(**restored)


# This is the sole declaration of public forward-solve defaults.  Its key is
# the installed Nova package version; changing a value therefore belongs to a
# Nova release and every resolved receipt retains both the values and that key.
FORWARD_SOLVE_DEFAULTS: Mapping[str, ForwardSolvePolicy] = MappingProxyType(
    {NOVA_VERSION: ForwardSolvePolicy()}
)


def declared_forward_solve_policy(
    nova_version: str = NOVA_VERSION,
) -> ForwardSolvePolicy:
    """Return the immutable defaults declared for one installed Nova version."""

    try:
        return FORWARD_SOLVE_DEFAULTS[nova_version]
    except KeyError as error:
        raise KeyError(
            f"Nova {nova_version!r} has no declared forward solve policy"
        ) from error


def resolve_forward_solve_policy(
    *,
    route: SolveRoute | None = None,
    overrides: Mapping[str, JsonScalar] | None = None,
    nova_version: str = NOVA_VERSION,
) -> ForwardSolvePolicy:
    """Resolve one route and its explicit deviations from the sole default table."""

    policy = declared_forward_solve_policy(nova_version)
    deviations = dict(overrides or {})
    if route is not None:
        deviations["route"] = route
    return replace(policy, **deviations) if deviations else policy


@dataclass(frozen=True, slots=True)
class ExplicitSolveSeed:
    """An explicitly supplied total-flux state used as the solve seed."""

    state: object

    def resolve(self, _profile: object, *, current: object | None = None) -> object:
        """Return the state unchanged so its dtype and bytes remain authoritative."""

        del current
        return self.state

    def provenance(self) -> SolveSeedProvenance:
        """Describe the caller-owned state that supplied this seed."""

        return SolveSeedProvenance(kind="explicit")


@dataclass(frozen=True, slots=True)
class SolveSeedProvenance:
    """Stable receipt description of how a public solve obtained its seed."""

    kind: Literal["explicit", "cold_seed_portfolio"]
    requested_class: Literal["limited", "diverted"] | None = None
    plasma_current: float | None = None
    centroid: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, JsonScalar | tuple[float, float] | None]:
        """Return the JSON-native description carried by a solve receipt."""

        return {
            "kind": self.kind,
            "requested_class": self.requested_class,
            "plasma_current": self.plasma_current,
            "centroid": self.centroid,
        }


@dataclass(frozen=True, slots=True)
class ColdSeedPortfolio:
    """Construct one selected cold branch through ``profile.cold_seed_portfolio``."""

    plasma_current: float
    centroid: tuple[float, float]
    requested_class: Literal["limited", "diverted"] = "limited"
    radius_fraction: float | None = None
    diverted_geometry: object | None = None

    def __post_init__(self) -> None:
        """Freeze the physical inputs that identify a cold-seed construction."""

        centroid = tuple(float(value) for value in self.centroid)
        if len(centroid) != 2:
            raise ValueError("cold-seed centroid must be a radius, height pair")
        if not np.all(np.isfinite(centroid)):
            raise ValueError("cold-seed centroid must be finite")
        if not np.isfinite(self.plasma_current):
            raise ValueError("cold-seed plasma current must be finite")
        if self.requested_class not in {"limited", "diverted"}:
            raise ValueError("cold-seed class must be limited or diverted")
        object.__setattr__(self, "centroid", centroid)

    def resolve(
        self,
        profile: object,
        *,
        current: object | None = None,
        plasma_current: object | None = None,
        centroid: object | None = None,
    ) -> object:
        """Return the selected branch from the profile's cold portfolio.

        ``plasma_current`` and ``centroid`` replace the frozen construction
        inputs for one call, so a batched caller can hand the construction
        traced per-slice values under ``jit``/``vmap``; omitting them keeps the
        policy's own inputs, which are the values its provenance records.
        """

        portfolio = profile.cold_seed_portfolio(
            self.plasma_current if plasma_current is None else plasma_current,
            self.centroid if centroid is None else centroid,
            current=current,
            radius_fraction=self.radius_fraction,
            diverted_geometry=self.diverted_geometry,
        )
        index = 0 if self.requested_class == "limited" else 1
        return portfolio.branches.flux[index]

    def provenance(self) -> SolveSeedProvenance:
        """Record the selected portfolio branch and physical construction inputs."""

        return SolveSeedProvenance(
            kind="cold_seed_portfolio",
            requested_class=self.requested_class,
            plasma_current=float(self.plasma_current),
            centroid=self.centroid,
        )


@dataclass(frozen=True, slots=True)
class ForwardSolveRequest:
    """Physical inputs and one fully resolved policy for a forward solve.

    ``constraint_pairs`` is the static tuple boundary for typed augmented
    constraints.  Existing ``constraint_pins`` remain post-solve validation
    claims, so the two meanings cannot be conflated.

    ``vertical_pin="omit"`` explicitly selects the unconstrained Krylov route;
    an absent pin retains the declared inactive row for fixed-shape requests.

    ``clip_mode`` is request-owned state.  An omitted mode resolves to the
    production ``"chord"`` default, while an explicit mode is carried through
    the request, its resolved defaults, and its receipt.
    """

    carrier_identity: str
    source_profile: ForwardSource
    seed_policy: ExplicitSolveSeed | ColdSeedPortfolio
    policy: ForwardSolvePolicy
    route: SolveRoute
    target_current: object | None = None
    requested_class: object | None = None
    constraint_pins: ConstraintPinSet | None = None
    constraint_pairs: tuple[ConstraintPair, ...] = ()
    vertical_pin: VerticalPositionPin | Literal["omit"] | None = None
    current: object | None = None
    prescribed_current: object | None = None
    enforce: tuple[str, ...] = ()
    compilation_cache_hit: bool = False
    clip_mode: SupportClipMode = "chord"

    def __post_init__(self) -> None:
        """Require a self-consistent, statically shaped request."""

        if not self.carrier_identity:
            raise ValueError("carrier_identity cannot be empty")
        if self.route != self.policy.route:
            raise ValueError("request route must equal its resolved policy route")
        object.__setattr__(self, "constraint_pairs", tuple(self.constraint_pairs))
        object.__setattr__(self, "enforce", tuple(self.enforce))
        if isinstance(self.vertical_pin, str) and self.vertical_pin != "omit":
            raise ValueError("vertical_pin must be a declared pin or 'omit'")
        if self.clip_mode not in {"chord", "exact", "chord_cells"}:
            raise ValueError(f"unknown support clip mode {self.clip_mode!r}")

    @classmethod
    def from_defaults(
        cls,
        *,
        carrier_identity: str,
        source_profile: object,
        seed_policy: ExplicitSolveSeed | ColdSeedPortfolio,
        nova_version: str = NOVA_VERSION,
        policy_overrides: Mapping[str, JsonScalar] | None = None,
        **inputs: object,
    ) -> ForwardSolveRequest:
        """Build a request from the version-keyed declaration plus deviations.

        An omitted ``clip_mode`` uses the production ``"chord"`` default; an
        explicit mode passes through unchanged.
        """

        policy = declared_forward_solve_policy(nova_version)
        if policy_overrides:
            policy = replace(policy, **dict(policy_overrides))
        return cls(
            carrier_identity=carrier_identity,
            source_profile=source_profile,
            seed_policy=seed_policy,
            policy=policy,
            route=policy.route,
            **inputs,
        )


@dataclass(frozen=True, slots=True)
class ResolvedForwardSolveDefaults:
    """Versioned policy values and every deviation that actually ran."""

    nova_version: str
    policy: ForwardSolvePolicy
    deviations: tuple[tuple[str, JsonScalar], ...]
    compilation_cache_directory: str | None
    clip_mode: SupportClipMode

    @classmethod
    def from_policy(
        cls,
        policy: ForwardSolvePolicy,
        *,
        nova_version: str = NOVA_VERSION,
        compilation_cache_directory: str | None = None,
        clip_mode: SupportClipMode = "chord",
    ) -> ResolvedForwardSolveDefaults:
        """Compare one resolved policy with its version's declared defaults.

        An omitted ``clip_mode`` uses the production ``"chord"`` default, so a
        receipt always records a concrete mode.
        """

        if clip_mode not in {"chord", "exact", "chord_cells"}:
            raise ValueError(f"unknown support clip mode {clip_mode!r}")
        default = declared_forward_solve_policy(nova_version)
        default_values = default.to_dict()
        actual_values = policy.to_dict()
        deviations = tuple(
            (name, actual_values[name])
            for name in actual_values
            if actual_values[name] != default_values[name]
        )
        return cls(
            nova_version=nova_version,
            policy=policy,
            deviations=deviations,
            compilation_cache_directory=compilation_cache_directory,
            clip_mode=clip_mode,
        )

    def to_dict(self) -> dict[str, object]:
        """Return the stable JSON receipt block."""

        return {
            "nova_version": self.nova_version,
            "policy": self.policy.to_dict(),
            "deviations": dict(self.deviations),
            "compilation_cache_directory": self.compilation_cache_directory,
            "clip_mode": self.clip_mode,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ResolvedForwardSolveDefaults:
        """Restore a resolved-defaults block after JSON transport."""

        expected = {
            "nova_version",
            "policy",
            "deviations",
            "compilation_cache_directory",
            "clip_mode",
        }
        if set(payload) != expected:
            raise ValueError(
                "resolved defaults need version, policy, deviations, "
                "and cache directory"
            )
        policy_payload = payload["policy"]
        deviation_payload = payload["deviations"]
        if not isinstance(policy_payload, Mapping) or not isinstance(
            deviation_payload, Mapping
        ):
            raise TypeError("policy and deviations must be mappings")
        policy = ForwardSolvePolicy.from_dict(policy_payload)
        cache_directory = payload["compilation_cache_directory"]
        if cache_directory is not None and not isinstance(cache_directory, str):
            raise TypeError("compilation cache directory must be a string or null")
        restored = cls.from_policy(
            policy,
            nova_version=str(payload["nova_version"]),
            compilation_cache_directory=cache_directory,
            clip_mode=str(payload["clip_mode"]),
        )
        if dict(restored.deviations) != dict(deviation_payload):
            raise ValueError("resolved-default deviations disagree with the policy")
        return restored


@dataclass(frozen=True, slots=True)
class ForwardSolveReceipt:
    """Terminal forward state together with numerical and provenance telemetry."""

    terminal_state: ForwardEquilibrium
    qualified: jax.Array | bool
    termination_reason: jax.Array | int
    residual_history: jax.Array
    changed_mask_entries: jax.Array
    support_cell_count: jax.Array
    globalisation_decisions: tuple[jax.Array, jax.Array]
    amplitude_history: jax.Array
    topology_read: ForwardTopologyState | None
    polish_receipt: Mapping[str, jax.Array] | None
    compilation_cache_hit: bool
    wall_seconds: float
    resolved_defaults: ResolvedForwardSolveDefaults
    seed_provenance: SolveSeedProvenance | None = None
    attempted_newton_promotions: jax.Array | int = 0
    accepted_newton_promotions: jax.Array | int = 0

    @property
    def equilibrium(self) -> ForwardEquilibrium:
        """Return the terminal equilibrium under its domain-specific name."""

        return self.terminal_state

    @property
    def clip_mode(self) -> SupportClipMode:
        """Return the request clip mode persisted in receipt provenance."""

        return self.resolved_defaults.clip_mode

    @property
    def constraints(self) -> tuple[ConstraintRecord, ...]:
        """Return terminal augmented-row records in request tuple order."""

        return self.terminal_state.constraints


__all__ = [
    "ColdSeedPortfolio",
    "ExplicitSolveSeed",
    "FORWARD_SOLVE_DEFAULTS",
    "ForwardSolveMemberData",
    "ForwardSolvePolicy",
    "ForwardSolveReceipt",
    "ForwardSolveRequest",
    "ResolvedForwardSolveDefaults",
    "SampledFluxFunction",
    "SolveSeedProvenance",
    "SolveRoute",
    "SupportClipMode",
    "TopologyPolicy",
    "declared_forward_solve_policy",
    "default_forward_compilation_cache_root",
    "resolve_forward_solve_policy",
]
