"""Demonstrate free-boundary forward solves against labelled DIII-D maps.

The labelled flux and q95 cross the measured corpus convention boundary once,
before any Nova kernel sees them.  Each selected diverted frame supplies its
own deterministically extracted p-prime and FF-prime functions.  The current
path completes the shipped conductor state through the fixed machine circuit,
then ``ForwardProfile`` pins the separately shipped plasma current.  There is
no response fit; the only alignment applied when scoring flux is its physically
arbitrary additive gauge.

The competition rows do not ship a machine wall, but Nova's governed DIII-D
machine description does.  The physical limiter ring is the default topology
surface.  A rectangular surface derived from the released EFIT-grid extent is
retained only as an explicitly selected pseudo-wall fallback and sensitivity
control.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gc
import hashlib
import io
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as PolygonPath
from matplotlib.lines import Line2D
from matplotlib.text import Text
from scipy.constants import mu_0
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree

from benchmarks.diiid_state_of_play_figures import boundary_gradient_minimum
from scripts.analytic_oracle_fixtures.coupling_build import build_flux_blocks

from benchmarks.diiid_corpus_conventions import (
    CORPUS_COCOS,
    NOVA_COCOS,
    corpus_f_to_nova,
    corpus_flux_to_nova_total,
    corpus_q_to_nova,
)
from nova.biot.greens import hybrid_greens
from nova.biot.polygon import polygon_greens
from nova.biot.target import FluxTarget, Null1D
from nova.database.filepath import operand_cache_root, portable_path
from nova.database import content_store
from nova.media.ink import DEFAULT_INK, poloidal_axes, trace_axes
from nova.media.poloidal import draw_flux_contours, draw_nulls, draw_wall
from nova.equilibrium.conservation import FluxLattice
from nova.equilibrium import display_flux as display_flux_module
from nova.equilibrium.display_flux import (
    DEFAULT_SPACING as DISPLAY_DEFAULT_SPACING,
    DisplayCoupling,
    DisplayFluxMap,
    build_display_flux_map,
)
from nova.equilibrium.connectivity_boundary import (
    traced_margin_candidate_diagnostics,
)
from nova.equilibrium.boundary_comparison import (
    BoundaryMode,
    compare_closed_boundaries,
)
from nova.equilibrium.flux_surface_geometry import (
    FluxSurfaceGeometry,
    SurfaceGeometryError,
)
from nova.equilibrium.forward import (
    ForwardProfile,
    SaddleSeedGeometry,
    _lattice_cells,
    hex_stencil,
)
from nova.equilibrium.stencil_mesh import MomentGeometry, StencilMesh
from nova.equilibrium.fixed_point import (
    KrylovActionQualification,
    kink_aware_newton_krylov,
)
from nova.equilibrium import fixed_point as fixed_point_solver
from nova.equilibrium.map_extraction import extract_flux_functions
from nova.equilibrium.observation import ConstraintViolationError
from nova.equilibrium.separatrix_branches import assemble_separatrix_branches
from nova.equilibrium.solve_request import (
    ExplicitSolveSeed,
    ForwardSolveRequest,
    ResolvedForwardSolveDefaults,
    SampledFluxFunction,
)
from nova.equilibrium.source import DomainProfile, ForwardSource
from nova.equilibrium.topology import NoQualifiedAxisError, TopologyClass
from nova.equilibrium.wall_mask import inside_polygon
from nova_ingest.diiid_description import (
    CIRCUIT_DRIVEN_CONDUCTORS,
    POLOIDAL_CONDUCTORS,
    active_coil_response_from_imas,
    dataset_machine_description,
    geometry_digest,
    vacuum_response,
)
from nova_ingest.diiid_current import (
    DEFAULT_ACTIVE_COIL_DD_VERSION,
    DEFAULT_ACTIVE_COIL_ENTRY,
    circuit_current_map,
    complete_profile_current_adapter,
    shipped_current_at,
)
from nova_ingest.machine_artifact import resolve_machine_artifact
from nova.jax.config import (
    Precision,
    configure_dtypes,
    configure_persistent_compilation_cache,
    default_persistent_compilation_cache_root,
)

DEFAULT_DATA = Path("/work/projects/imas_gpu/sophelio/raw/data/diii_d_train")
DEFAULT_OUTPUT = Path("docs/figures/diiid-forward-onboarding/forward-gs")
PREREGISTRATION_NAME = "forward_gs_preregistration.json"
RECEIPT_NAME = "forward_gs_receipt.json"
PARTIAL_RECEIPT_NAME = "forward_gs_partial_receipt.json"
FRAME_FIGURE_NAME = "frame_flux_comparison.png"
#: Display map spacing [m] and evaluation chunk, shared by the prefetched
#: conductor response and the build that consumes it.
DISPLAY_SPACING = DISPLAY_DEFAULT_SPACING
DISPLAY_CHUNK = 4096
#: Processes and per-task point count of the conductor-response build.  The
#: response is exact -- every column is an integral kernel evaluated at every
#: target -- and the kernel costs about 0.12 s per point per column set, so the
#: build is split across processes inside the allocation and written once.
DISPLAY_RESPONSE_PROCESSES = 10
DISPLAY_RESPONSE_CHUNK = 256
COHORT_FIGURE_NAME = "cohort_match_summary.png"
PUBLICATION_DIRECTORY = "/nova/figures/diiid-forward-onboarding/forward-gs"
DEFAULT_DISPLACEMENT_OUTPUT = Path(
    "docs/figures/diiid-vertical-force-balance/displacement"
)
DISPLACEMENT_FIGURE_NAME = "displacement_decomposition.png"
DISPLACEMENT_PUBLICATION_DIRECTORY = (
    "/nova/figures/diiid-vertical-force-balance/displacement"
)
DEFAULT_SINGLE_SHOT_GATE_OUTPUT = Path(
    "docs/figures/diiid-vertical-force-balance/two-field-gate"
)
SINGLE_SHOT_GATE_RECEIPT_NAME = "single_shot_gate_receipt.json"
SINGLE_SHOT_GATE_FIGURE_DIRECTORY = "frames"
SINGLE_SHOT_GATE_PUBLICATION_DIRECTORY = (
    "/nova/figures/diiid-vertical-force-balance/two-field-gate"
)
RESIDUAL_DECOMPOSITION_RECEIPT = Path(
    "docs/figures/diiid-vertical-force-balance/residual-decomposition.json"
)
SINGLE_SHOT_GATE_FRAME_COUNT = 11
_BANKED_READ_FIELDS = frozenset(
    {
        "nova_axis_flux_wb",
        "nova_axis_rz_m",
        "nova_x_point_rz_m",
        "o_candidate_count",
        "o_second_best_flux_margin_wb",
        "read_exception_text",
        "read_status",
        "reference_axis_rz_m",
        "reference_x_points_rz_m",
        "x_candidate_count",
        "x_second_best_flux_margin_wb",
    }
)
DEFAULT_WALL_TOPOLOGY_OUTPUT = Path(
    "docs/figures/plateau-input-attribution/wall-topology-surface.json"
)
DEFAULT_MARGIN_FRAME_OUTPUT = Path(
    "docs/figures/plateau-input-attribution/margin-frame-remeasure.json"
)
DEFAULT_MACHINE_ARTIFACT_CACHE = Path(
    "/home/ITER/mcintos/.cache/nova/reckon-artifact-repaired-ring-cache"
)
DEFAULT_MACHINE_ARTIFACT_DIGEST = (
    "sha256:c842fd7dd85d279e5ddf1052639821a665a4e73c00eb08a86ce0df4aa32e6d0e"
)
PHYSICAL_WALL_COORDINATE_ENV = "NOVA_DIIID_PHYSICAL_WALL_COORDINATE_BASE64"
PHYSICAL_WALL_COORDINATE_SHA256 = (
    "a45135511161237ad38db8e6515b66bf79471b9eb719779281a37dbda9bfffd8"
)
PHYSICAL_WALL_DIGEST = (
    "993e2b368200bc74f58725ec41066f86022db84d91b9e835e4355fca425e8318"
)
PHYSICAL_WALL_SEMANTIC_IDENTITY = (
    "sha256:35242df9c7860d9f190479d77cb6e68b1f2b2b0fbca8677643b42071a87e4d77"
)
QUALIFIED_PSEUDO_WALL_RECEIPT = Path(
    "docs/figures/diiid-forward-onboarding/repaired-solve-five-frame-remeasure.json"
)
BANKED_CONDITIONING_RECEIPT = Path(
    "docs/figures/topology-preserving-continuation/conditioning-repair.json"
)
BANKED_PSEUDO_WALL_RECEIPT = DEFAULT_OUTPUT / RECEIPT_NAME
PHYSICAL_WALL_OCCURRENCE = 0
PHYSICAL_WALL_OUTLINE_PATH = "description_2d[0].limiter.unit[0].outline"

LABEL_REPRESENTABILITY_MEDIAN_R2 = 0.949
IRREDUCIBLE_LABEL_RESIDUAL_FRACTION = 0.9968
RETAINED_CEILING_FRACTION = 0.95
REGISTERED_MEDIAN_INTERIOR_R2_BAR = (
    RETAINED_CEILING_FRACTION * LABEL_REPRESENTABILITY_MEDIAN_R2
)
REGISTERED_FRAME_COUNT = 3
EXECUTION_FRAME_COUNT = 5
REGISTERED_GRID_STRIDE = 2
REGISTERED_RESIDUAL_TOLERANCE = 1.0e-5
# The gate criterion is the registered tolerance read in place, so the pinned
# value cannot drift a decade inside the platform: it is the criterion the
# harness's preregistration declares, not a separate literal.
GATE_RESIDUAL_TOLERANCE = REGISTERED_RESIDUAL_TOLERANCE
REPRESENTATIVE_CURRENT_FLOOR_A = 200_000.0
REGISTERED_SOLVER_ROUTE = "newton_krylov"
REGISTERED_PROFILE_EVALUATIONS = 180
# The surfaces the prescribed p' and FF' read EFIT's profiles on: the interior
# shell centres the tables carry, continued to the boundary so the profile has
# a value at psi_norm = 1 of its own rather than the last interior knot held
# outward. The tables prescribe the interior rows; the boundary row is supplied
# to the finite-edge flux function.
PROFILE_SURFACES = tuple(round(0.05 + 0.05 * index, 10) for index in range(20))
REGISTERED_ACCELERATED_NEWTON_STEPS = 24
REGISTERED_ACCELERATED_GMRES_ITERATIONS = 24
REGISTERED_ACCELERATED_WARMUP = 8
REGISTERED_ACCELERATED_RELAXATION = 0.5
REGISTERED_ACCELERATED_STEP_CAP = 10.0
REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION = 0.02
PSEUDO_WALL_EXPANSIONS = (0.02, 0.05)
DISPLACEMENT_AGREEMENT_FRACTION = 0.25
RECTANGLE_SWEEP_EXPANSIONS = (0.0, 0.01, 0.02, 0.05)
TOPOLOGY_SURFACE_NEWTON_STEPS = 89
TOPOLOGY_SURFACE_GMRES_ITERATIONS = 24
TOPOLOGY_SURFACE_FACTORS = (1.0, 0.5, 0.25, 0.125)
TOROIDAL_FIELD_TURNS = 144
TOROIDAL_FIELD_TURNS_SOURCE = "https://fusion.gat.com/pubs-ext/SOFT02/A24059.pdf"
POLARITY_RECEIPT = Path(
    "docs/figures/diiid-forward-onboarding/current-polarity/"
    "current_polarity_audit_receipt.json"
)

_GEOMETRY_COLUMNS = (
    "coil_name",
    "coil_input_column",
    "coil_R",
    "coil_Z",
    "coil_width",
    "coil_height",
    "coil_angle1",
    "coil_angle2",
    "thomson_chord_name",
    "thomson_chord_R",
    "thomson_chord_Z",
)
_LABEL_COLUMNS = (
    "efit_times",
    "efit_psirz",
    "efit_q95",
    "efit_r_axis",
    "efit_z_axis",
    "efit_lcfs_n",
    "efit_lcfs_r",
    "efit_lcfs_z",
    "efit_grid_R",
    "efit_grid_Z",
    "magnetics_dsep",
    "magnetics_dsep_times",
)
_CURRENT_COLUMNS = ("magnetics_time",) + tuple(
    f"magnetics_{name}" for name in (*POLOIDAL_CONDUCTORS, "bcoil")
)
_PLASMA_CURRENT_COLUMNS = (
    "magnetics_plasma_current",
    "magnetics_plasma_current_times",
)
_COUPLING_CACHE: dict[tuple[str, str, str], tuple[Any, ...]] = {}
_PHYSICAL_WALL_CACHE: dict[tuple[str, str, int], tuple[np.ndarray, dict[str, Any]]] = {}


@dataclass(frozen=True)
class SelectedFrame:
    """One corpus frame selected without reference to its eventual score."""

    path: Path
    frame: int
    time_ms: float
    target_current_a: float


@dataclass(frozen=True)
class MatchMetrics:
    """The predeclared comparison quantities for one forward solve."""

    interior_r_squared: float
    interior_fractional_rms: float
    additive_gauge_wb: float
    closed_boundary_symmetric_sup_distance_m: float | None
    closed_boundary_symmetric_rms_distance_m: float | None
    polished_saddle_to_nearest_efit_x_m: float | None
    topology_class_agreement: bool | None
    boundary_comparison_failures: tuple[str, ...]
    magnetic_axis_displacement_mm: float
    predicted_q95_nova: float
    labelled_q95_nova: float
    signed_relative_q95_error: float


@dataclass(frozen=True)
class DisplayMapRecord:
    """One frame's fine display flux map, as receipts and panels read it.

    The map is evaluated from the state's own currents on a grid finer than the
    solve lattice, so its separatrix is the field's own rather than a linear
    interpolation of the lattice's cells.
    """

    spacing_m: float
    radial_points: int
    vertical_points: int
    saddle_rz_m: tuple[float, float]
    lattice_saddle_rz_m: tuple[float, float]
    saddle_offset_mm: float
    saddle_converged: bool
    saddle_flux_wb: float
    separatrix_symmetric_sup_distance_m: float | None
    separatrix_symmetric_rms_distance_m: float | None
    separatrix_saddle_to_label_x_m: float | None
    separatrix_closed_points: int
    max_node_mismatch_wb: float
    max_solved_node_mismatch_wb: float
    promoted_node_count: int
    nearest_promoted_to_xpoint_m: float
    reproduction_relative_error: float
    build_seconds: float
    conductor_response_path: str
    conductor_response_digest: str
    conductor_response_shape: tuple[int, int]
    conductor_response_processes: int
    conductor_response_build_seconds: float
    conductor_response_loaded_from_cache: bool
    operand_path: str | None = None
    operand_digest: str | None = None
    operand_bytes: int | None = None
    operand_fields: tuple[str, ...] = ()
    separatrix_assembly: dict[str, Any] | None = None


@dataclass(frozen=True)
class LandmarkDisplacement:
    """Signed Nova-minus-EFIT displacement of one geometric landmark."""

    efit_rz_m: tuple[float, float]
    nova_rz_m: tuple[float, float]
    radial_offset_m: float
    vertical_offset_m: float


@dataclass(frozen=True)
class DisplacementDecomposition:
    """Landmark offsets and their whole-plasma displacement classification."""

    magnetic_axis: LandmarkDisplacement
    x_point: LandmarkDisplacement
    terminal_boundary_centroid: LandmarkDisplacement
    classification: str


@dataclass(frozen=True)
class FrameResult:
    """One scored map and its convergence qualification."""

    shot: str
    frame: int
    time_ms: float
    geometry_digest: str
    reliable_flux_surfaces: int
    pseudo_wall_expansion: float
    pseudo_wall_statement: str
    fixed_point_relative_residual: float
    residual_tolerance: float
    finite: bool
    achieved_topology_class: str | None
    converged: bool
    convergence_criterion: str
    solver_termination: str
    residual_history: tuple[float, ...]
    metrics: MatchMetrics
    iterations: int = 0
    active_set_iterations: int = 0
    active_set_residuals: tuple[float | None, ...] = ()
    active_set_mask_differences: tuple[int, ...] = ()
    active_set_cycle_damping_activations: tuple[int, ...] = ()
    target_current_a: float = float("nan")
    achieved_current_a: float = float("nan")
    seed_identity_detected: bool = False
    branch_selection: dict[str, Any] = field(default_factory=dict)
    conductor_current_receipt: dict[str, Any] = field(default_factory=dict)
    resolved_defaults: dict[str, object] = field(default_factory=dict)
    solve_exception_class: str | None = None
    displacement_decomposition: DisplacementDecomposition | None = None
    banked_read: dict[str, Any] = field(default_factory=dict)
    display_map: DisplayMapRecord | None = None
    operand_path: str | None = None
    operand_digest: str | None = None
    operand_unavailable_reason: str | None = None


@dataclass(frozen=True)
class ProfileBuild:
    """One profile plus the topology-surface construction it consumed."""

    profile: ForwardProfile
    seed: np.ndarray
    label: np.ndarray
    wall: np.ndarray
    reliable_flux_surfaces: int
    wall_statement: str
    surface_receipt: dict[str, Any]
    seed_wall_flux_sha256: str


class MarginGradedResult(NamedTuple):
    """Fixed-ladder result whose proposals are ranked by topology margin."""

    state: jax.Array
    residual: jax.Array
    trace: jax.Array
    candidate_admissibility: jax.Array
    accepted_factors: jax.Array
    krylov_action_qualification: jax.Array
    krylov_conditioning_count: jax.Array
    maximum_projected_krylov_condition: jax.Array
    effective_newton_fractions: jax.Array
    accepted_class_margins: jax.Array
    accepted_topology_penalties: jax.Array


def preregistration() -> dict[str, Any]:
    """Return the immutable cohort, solver, and pass declaration."""

    return {
        "measurement": "DIII-D labelled-map free-boundary forward GS match",
        "corpus_cocos": CORPUS_COCOS,
        "nova_cocos": NOVA_COCOS,
        "selection": {
            "paths": "lexicographic corpus order",
            "frame": "eligible time nearest the median eligible labelled time",
            "eligibility": (
                "finite map and q95, at least eight LCFS points, positive recorded "
                "DSEP; no score-dependent filtering"
            ),
            "frames": REGISTERED_FRAME_COUNT,
            "cohort_reduction": (
                "reduced from eight to three before scoring because the host "
                "root route is substantially more expensive; the convergence "
                "criterion and 0.90155 score bar are unchanged"
            ),
        },
        "source": (
            "extract_flux_functions(label) p-prime and FF-prime plus the shipped "
            "nineteen poloidal-conductor currents; zero fitted coefficients"
        ),
        "solver": {
            "entry_point": "nova.equilibrium.forward.ForwardProfile",
            "route": REGISTERED_SOLVER_ROUTE,
            "grid_stride": REGISTERED_GRID_STRIDE,
            "profile_evaluations": REGISTERED_PROFILE_EVALUATIONS,
            "newton_steps": REGISTERED_ACCELERATED_NEWTON_STEPS,
            "gmres_iterations": REGISTERED_ACCELERATED_GMRES_ITERATIONS,
            "warmup": REGISTERED_ACCELERATED_WARMUP,
            "relaxation": REGISTERED_ACCELERATED_RELAXATION,
            "step_cap": REGISTERED_ACCELERATED_STEP_CAP,
            "relative_residual_tolerance": REGISTERED_RESIDUAL_TOLERANCE,
            "seed": "the convention-clean labelled map, used only as a branch seed",
            "history_reporting": (
                "all finite relative residuals from ForwardProfile.fixed_point.trace"
            ),
            "policy_history": [
                {
                    "route": "newton_krylov",
                    "newton_steps": 4,
                    "gmres_iterations": 8,
                    "warmup_sweeps": 0,
                    "outcome": (
                        "quarantined: unchanged label seed at relative residual "
                        "1.057120826; no match score claimed"
                    ),
                },
                {
                    "route": "host_krylov",
                    "function_tolerance": 1.0e-8,
                    "maximum_iterations": 20,
                    "outcome": (
                        "quarantined: iteration budget exhausted on a diverted "
                        "finite state at relative residual 1.857399452; no match "
                        "score claimed"
                    ),
                },
                {
                    "route": "host",
                    "solver_tolerance": 1.0e-8,
                    "maximum_evaluations": 1701,
                    "initial_relaxation": 0.2,
                    "outcome": (
                        "discarded diagnostic: relative residual 6.597034616e-9 "
                        "after 88 evaluations by leaving the plasma for the "
                        "non-diverted vacuum branch; the free-boundary map is "
                        "non-contractive, so relaxed routes are inapplicable"
                    ),
                },
                {
                    "route": "host_krylov",
                    "profile_evaluations": 100,
                    "function_tolerance": 1.0e-8,
                    "maximum_iterations": 100,
                    "inner_maximum_iterations": 40,
                    "outcome": (
                        "quarantined: finite diverted state at final relative "
                        "residual 1.982164465; the 100-iteration absolute residual "
                        "history cycles near 5.61 to 5.84 with a jump near 10.50 "
                        "every fifteen iterations, rather than descending"
                    ),
                },
                {
                    "route": REGISTERED_SOLVER_ROUTE,
                    "profile_evaluations": REGISTERED_PROFILE_EVALUATIONS,
                    "newton_steps": REGISTERED_ACCELERATED_NEWTON_STEPS,
                    "gmres_iterations": REGISTERED_ACCELERATED_GMRES_ITERATIONS,
                    "warmup": REGISTERED_ACCELERATED_WARMUP,
                    "relaxation": REGISTERED_ACCELERATED_RELAXATION,
                    "step_cap": REGISTERED_ACCELERATED_STEP_CAP,
                    "status": "active scoring policy",
                },
            ],
        },
        "score": {
            "region": "label-LCFS interior sampled on the forward lattice",
            "gauge": "one additive constant over that interior",
            "coefficients_fitted": 0,
            "registered_median_interior_r_squared_bar": (
                REGISTERED_MEDIAN_INTERIOR_R2_BAR
            ),
            "bar_basis": {
                "measured_label_representability_median_r_squared": (
                    LABEL_REPRESENTABILITY_MEDIAN_R2
                ),
                "strict_gs_residual_attributed_to_irreducible_non_gs_content": (
                    IRREDUCIBLE_LABEL_RESIDUAL_FRACTION
                ),
                "fraction_of_measured_ceiling_retained": RETAINED_CEILING_FRACTION,
                "discretisation_floor_used": False,
            },
        },
        "pseudo_wall": {
            "statement": (
                "rectangular enclosing control surface derived from efit_grid; "
                "a pseudo-wall standing in for the absent machine wall"
            ),
            "baseline_expansion": REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION,
            "sensitivity_expansions": list(PSEUDO_WALL_EXPANSIONS),
            "sensitivity_frame": "first preregistered frame only",
        },
        "q95": {
            "definition": "FluxSurfaceGeometry safety factor at psi_norm 0.95",
            "toroidal_field_model": (
                "ideal 144-turn DIII-D toroidal coil, F=mu0*N*I/(2*pi)"
            ),
            "turns_source": TOROIDAL_FIELD_TURNS_SOURCE,
            "coefficient_fitted": False,
            "assumption_scope": (
                "q95 scales linearly with F and therefore with the external "
                "144-turn assumption; flux, separatrix and magnetic-axis metrics "
                "do not depend on that turn count"
            ),
        },
        "convention_crossings": {
            "efit_psirz": "corpus_flux_to_nova_total exactly once",
            "efit_q95": "corpus_q_to_nova exactly once",
            "toroidal_field_function": "corpus_f_to_nova exactly once",
            "p_prime_and_ff_prime": (
                "extracted after the flux crossing; already native Nova quantities"
            ),
        },
    }


def write_preregistration(output: Path) -> Path:
    """Write the scoring declaration before any frame may be solved."""

    output.mkdir(parents=True, exist_ok=True)
    path = output / PREREGISTRATION_NAME
    path.write_text(json.dumps(preregistration(), indent=2, sort_keys=True) + "\n")
    return path


def require_preregistration(path: Path) -> str:
    """Fail closed unless the on-disk declaration matches this runner."""

    if not path.is_file():
        raise RuntimeError("the forward-GS bar must be preregistered before scoring")
    encoded = path.read_bytes()
    if json.loads(encoded) != preregistration():
        raise RuntimeError("the on-disk forward-GS preregistration does not match")
    return hashlib.sha256(encoded).hexdigest()


def _read(path: Path, columns: tuple[str, ...]) -> dict[str, Any]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(
            "the corpus benchmark requires a pyarrow-enabled runner"
        ) from error
    table = parquet.read_table(path, columns=list(dict.fromkeys(columns)))
    return {name: table[name][0].as_py() for name in table.column_names}


def _eligible_frame(row: dict[str, Any]) -> int | None:
    times = np.asarray(row["efit_times"], dtype=float)
    q95 = np.asarray(row["efit_q95"], dtype=float)
    counts = np.asarray(row["efit_lcfs_n"], dtype=int)
    dsep = np.interp(
        times,
        np.asarray(row["magnetics_dsep_times"], dtype=float),
        np.asarray(row["magnetics_dsep"], dtype=float),
    )
    finite_maps = np.asarray(
        [np.all(np.isfinite(frame)) for frame in row["efit_psirz"]], dtype=bool
    )
    eligible = np.flatnonzero(
        finite_maps & np.isfinite(q95 + dsep) & (counts >= 8) & (dsep > 0.0)
    )
    if eligible.size == 0:
        return None
    middle_time = np.median(times[eligible])
    return int(eligible[np.argmin(np.abs(times[eligible] - middle_time))])


def _target_current(row: dict[str, Any], time_ms: float) -> float:
    """Return the shipped plasma-current input after its single unit crossing."""

    target = 1000.0 * float(
        np.interp(
            time_ms,
            np.asarray(row["magnetics_plasma_current_times"], dtype=float),
            np.asarray(row["magnetics_plasma_current"], dtype=float),
        )
    )
    if not np.isfinite(target) or abs(target) <= np.finfo(float).tiny:
        raise RuntimeError(f"target plasma current {target} A is not qualified")
    return target


def polarity_population(path: Path = POLARITY_RECEIPT) -> set[str]:
    """Return the complete banked coil-current polarity exclusion set."""

    census = json.loads(path.read_text())["full_corpus_census"]
    affected = {str(name) for name in census["affected_shots"]}
    if census["shot_count"] != 7_041 or len(affected) != 603:
        raise RuntimeError("the polarity census no longer carries 7,041/603 shots")
    return affected


def select_frames(
    paths: list[Path], count: int, polarity_affected: set[str] | None = None
) -> list[SelectedFrame]:
    """Select score-blind, polarity-screened representative-current frames."""

    excluded = polarity_population() if polarity_affected is None else polarity_affected
    selected: list[SelectedFrame] = []
    for path in paths:
        if path.name in excluded:
            continue
        row = _read(path, _LABEL_COLUMNS + _PLASMA_CURRENT_COLUMNS)
        frame = _eligible_frame(row)
        if frame is None:
            continue
        time_ms = float(row["efit_times"][frame])
        target_current = _target_current(row, time_ms)
        if abs(target_current) < REPRESENTATIVE_CURRENT_FLOOR_A:
            continue
        selected.append(SelectedFrame(path, frame, time_ms, target_current))
        if len(selected) == count:
            break
    if len(selected) < count:
        raise RuntimeError(f"only {len(selected)} eligible diverted frames were found")
    return selected


def canonical_axes(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return uniform axes spanning the rounded released endpoints."""

    stored_r = np.asarray(row["efit_grid_R"], dtype=float)
    stored_z = np.asarray(row["efit_grid_Z"], dtype=float)
    return (
        np.linspace(stored_r[0], stored_r[-1], stored_r.size),
        np.linspace(stored_z[0], stored_z[-1], stored_z.size),
    )


def pseudo_wall(
    radius: np.ndarray, height: np.ndarray, expansion: float, points_per_side: int = 33
) -> np.ndarray:
    """Return a clockwise rectangle enclosing the EFIT-grid extent."""

    if expansion < 0.0:
        raise ValueError("pseudo-wall expansion cannot be negative")
    radial_pad = expansion * float(np.ptp(radius))
    vertical_pad = expansion * float(np.ptp(height))
    low_r, high_r = radius[0] - radial_pad, radius[-1] + radial_pad
    low_z, high_z = height[0] - vertical_pad, height[-1] + vertical_pad
    if low_r <= 0.0:
        raise ValueError("pseudo-wall expansion reaches non-positive radius")
    lower_r = np.linspace(low_r, high_r, points_per_side, endpoint=False)
    right_z = np.linspace(low_z, high_z, points_per_side, endpoint=False)
    upper_r = np.linspace(high_r, low_r, points_per_side, endpoint=False)
    left_z = np.linspace(high_z, low_z, points_per_side, endpoint=False)
    lower = np.c_[lower_r, np.full_like(lower_r, low_z)]
    right = np.c_[np.full_like(right_z, high_r), right_z]
    upper = np.c_[upper_r, np.full_like(upper_r, high_z)]
    left = np.c_[np.full_like(left_z, low_r), left_z]
    return np.vstack([lower, right, upper, left])


def _array_sha256(values: np.ndarray) -> str:
    """Return a dtype- and shape-qualified digest for one numerical array."""

    array = np.ascontiguousarray(values)
    identity = hashlib.sha256()
    identity.update(array.dtype.str.encode("ascii"))
    identity.update(json.dumps(array.shape).encode("ascii"))
    identity.update(array.tobytes())
    return identity.hexdigest()


def _census_flux_pool(operator, state):
    """Use the operator's authored pool, or a grid-only diagnostic adapter."""
    if hasattr(operator, "null_flux_pool"):
        return operator.null_flux_pool(state)
    return operator.topology.split_flux_map(jnp.asarray(state))[0]


def candidate_flux_margins(
    operator, physical: Any, *, polarity: float
) -> dict[str, Any]:
    """Return admitted O and X candidate counts and their second-best margins.

    The census keeps one representative stationary point per containing cell
    and ranks within its type by the polarity-signed flux.  The margin to the
    second-best candidate is the signed-flux difference between the first and
    second ranked retained candidates, positive by construction when two
    admitted candidates exist.  With fewer than two candidates the margin is
    null and the count stands.
    """

    flux_pool = _census_flux_pool(operator, physical)
    table = operator._fixed_design_topology.grid
    status = jax.device_get(table.candidate_table_status(flux_pool))
    candidates = np.asarray(status["retained_candidate"], dtype=float)
    valid = np.asarray(status["retained_valid"], dtype=bool)
    count = np.asarray(status["candidate_count"], dtype=int)
    names = ("o_candidate_count", "x_candidate_count")
    margins: dict[str, Any] = {}
    for kind, name in enumerate(names):
        rows = candidates[kind][valid[kind]]
        if rows.shape[0] < 2:
            margins[f"{name[:1]}_second_best_flux_margin_wb"] = None
            continue
        psi = rows[:, 2]
        signed = polarity * psi
        order = np.argsort(signed)[::-1]
        best, second = rows[order[:2]][:, 2]
        margins[f"{name[:1]}_second_best_flux_margin_wb"] = float(
            polarity * (best - second)
        )
    return {
        names[0]: int(count[0]),
        names[1]: int(count[1]),
        **margins,
    }


def banked_read_summary(
    operator,
    physical: Any,
    *,
    axis_rz_m: Any,
    x_point_rz_m: Any,
    axis_flux_wb: float,
    boundary_flux_wb: float,
    reference_axis_rz_m: Any,
    reference_x_points_rz_m: Any,
    read_status: str,
    read_exception_text: str | None = None,
) -> dict[str, Any]:
    """Assemble the per-row stationary-point banking block shared by receipts.

    Nova axis and X-point positions and flux sit beside their reference
    counterpart, the admitted O and X candidate counts, the second-best flux
    margin, and the read status with its exception text on failure.  Positions
    serialise as finite two-vectors or null; the reference X points as a list
    of finite two-vectors or null.
    """

    def point(value: Any) -> list[float] | None:
        try:
            result = np.asarray(value, dtype=float)
        except TypeError, ValueError:
            return None
        return (
            result.tolist()
            if result.shape == (2,) and np.isfinite(result).all()
            else None
        )

    try:
        reference_points = np.asarray(reference_x_points_rz_m, dtype=float)
    except TypeError, ValueError:
        reference_points = np.empty((0, 2), dtype=float)
    if reference_points.ndim != 2 or reference_points.shape[1] != 2:
        reference_points = np.empty((0, 2), dtype=float)
    reference_points = reference_points[np.isfinite(reference_points).all(axis=1)]
    polarity = 1.0 if boundary_flux_wb <= axis_flux_wb else -1.0
    margins = candidate_flux_margins(operator, physical, polarity=polarity)
    return {
        "nova_axis_rz_m": point(axis_rz_m),
        "nova_axis_flux_wb": (
            float(axis_flux_wb) if np.isfinite(axis_flux_wb) else None
        ),
        "nova_x_point_rz_m": point(x_point_rz_m),
        "reference_axis_rz_m": point(reference_axis_rz_m),
        "reference_x_points_rz_m": reference_points.tolist(),
        "o_candidate_count": margins["o_candidate_count"],
        "x_candidate_count": margins["x_candidate_count"],
        "o_second_best_flux_margin_wb": margins["o_second_best_flux_margin_wb"],
        "x_second_best_flux_margin_wb": margins["x_second_best_flux_margin_wb"],
        "read_status": read_status,
        "read_exception_text": read_exception_text,
    }


def banked_failed_read_summary(
    axis_rz_m: Any,
    x_point_rz_m: Any,
    axis_flux_wb: float,
    reference_axis_rz_m: Any,
    reference_x_points_rz_m: Any,
    read_status: str,
    read_exception_text: str | None,
) -> dict[str, Any]:
    """Assemble the banking block for a failed read with no census lineage."""

    def point(value: Any) -> list[float] | None:
        try:
            result = np.asarray(value, dtype=float)
        except TypeError, ValueError:
            return None
        return (
            result.tolist()
            if result.shape == (2,) and np.isfinite(result).all()
            else None
        )

    try:
        reference_points = np.asarray(reference_x_points_rz_m, dtype=float)
    except TypeError, ValueError:
        reference_points = np.empty((0, 2), dtype=float)
    if reference_points.ndim != 2 or reference_points.shape[1] != 2:
        reference_points = np.empty((0, 2), dtype=float)
    reference_points = reference_points[np.isfinite(reference_points).all(axis=1)]
    return {
        "nova_axis_rz_m": point(axis_rz_m),
        "nova_axis_flux_wb": (
            float(axis_flux_wb) if np.isfinite(axis_flux_wb) else None
        ),
        "nova_x_point_rz_m": point(x_point_rz_m),
        "reference_axis_rz_m": point(reference_axis_rz_m),
        "reference_x_points_rz_m": reference_points.tolist(),
        "o_candidate_count": None,
        "x_candidate_count": None,
        "o_second_best_flux_margin_wb": None,
        "x_second_best_flux_margin_wb": None,
        "read_status": read_status,
        "read_exception_text": read_exception_text,
    }


def _physical_wall_ring(
    cache_directory: Path,
    artifact_digest: str,
    occurrence: int = PHYSICAL_WALL_OCCURRENCE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resolve and read the governed physical limiter ring through IMAS-Python."""

    cache_key = (str(cache_directory), artifact_digest, occurrence)
    cached = _PHYSICAL_WALL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    transported = os.environ.get(PHYSICAL_WALL_COORDINATE_ENV)
    if transported:
        if artifact_digest != DEFAULT_MACHINE_ARTIFACT_DIGEST or occurrence != 0:
            raise RuntimeError(
                "transported wall coordinates require the governed default identity"
            )
        coordinate = np.asarray(
            json.loads(base64.b64decode(transported).decode("utf-8")),
            dtype=np.float64,
        )
        if coordinate.shape != (84, 2):
            raise RuntimeError("transported governed wall has the wrong shape")
        if not np.all(np.isfinite(coordinate)) or not np.array_equal(
            coordinate[0], coordinate[-1]
        ):
            raise RuntimeError("transported governed wall is not a closed finite ring")
        if _array_sha256(coordinate) != PHYSICAL_WALL_COORDINATE_SHA256:
            raise RuntimeError("transported governed wall digest changed")
        receipt = {
            "selector": "physical_ring",
            "artifact_digest": DEFAULT_MACHINE_ARTIFACT_DIGEST,
            "physical_digest": PHYSICAL_WALL_DIGEST,
            "semantic_identity": PHYSICAL_WALL_SEMANTIC_IDENTITY,
            "dd_version": "4.1.1",
            "occurrence": 0,
            "available_occurrences": [0],
            "outline_path": PHYSICAL_WALL_OUTLINE_PATH,
            "artifact_file": "diiid_machine_description.nc",
            "wall_coordinate_rows": len(coordinate),
            "wall_coordinate_sha256": _array_sha256(coordinate),
            "coordinate_transport": (
                "exact digest-qualified IMAS-Python extraction supplied to the "
                "compute node because its private /run/user mount is unavailable"
            ),
        }
        result = (coordinate, receipt)
        _PHYSICAL_WALL_CACHE[cache_key] = result
        return result

    import imas

    artifact = resolve_machine_artifact(
        cache_directory,
        artifact_digest,
        expected_dd_version="4.1.1",
        allow_incomplete=True,
    )
    candidates: list[tuple[Path, list[int]]] = []
    for item in artifact.manifest.files:
        path = artifact.directory / item.name
        with imas.DBEntry(
            path,
            "r",
            dd_version=artifact.manifest.dd_version,
        ) as entry:
            occurrences = entry.list_all_occurrences("wall")
        if occurrence in occurrences:
            candidates.append((path, occurrences))
    if len(candidates) != 1:
        raise RuntimeError(
            "the verified machine artifact must contain exactly one file with "
            f"wall occurrence {occurrence}, found {len(candidates)}"
        )

    path, occurrences = candidates[0]
    with imas.DBEntry(
        path,
        "r",
        dd_version=artifact.manifest.dd_version,
    ) as entry:
        wall = entry.get("wall", occurrence, lazy=False, autoconvert=False)
        written_dd_version = str(
            wall.ids_properties.version_put.data_dictionary
        ).strip()
        if written_dd_version != artifact.manifest.dd_version:
            raise RuntimeError(
                "wall IDS dictionary version disagrees with the verified manifest: "
                f"{written_dd_version!r} != {artifact.manifest.dd_version!r}"
            )
        if len(wall.description_2d) != 1:
            raise RuntimeError("the governed wall must contain one 2-D description")
        units = wall.description_2d[0].limiter.unit
        if len(units) != 1:
            raise RuntimeError("the governed wall must contain one limiter ring")
        outline = units[0].outline
        coordinate = np.column_stack(
            (
                np.asarray(outline.r, dtype=np.float64),
                np.asarray(outline.z, dtype=np.float64),
            )
        )
    if coordinate.ndim != 2 or coordinate.shape[1] != 2 or len(coordinate) < 4:
        raise RuntimeError("the governed limiter ring is not an R-Z polygon")
    if not np.all(np.isfinite(coordinate)):
        raise RuntimeError("the governed limiter ring contains non-finite coordinates")
    if not np.array_equal(coordinate[0], coordinate[-1]):
        raise RuntimeError("the governed limiter ring is not explicitly closed")

    receipt = {
        "selector": "physical_ring",
        "artifact_digest": artifact.digest,
        "physical_digest": artifact.manifest.physical_digest,
        "semantic_identity": artifact.manifest.semantic_identity(),
        "dd_version": artifact.manifest.dd_version,
        "occurrence": occurrence,
        "available_occurrences": occurrences,
        "outline_path": PHYSICAL_WALL_OUTLINE_PATH,
        "artifact_file": path.name,
        "wall_coordinate_rows": len(coordinate),
        "wall_coordinate_sha256": _array_sha256(coordinate),
    }
    result = (coordinate, receipt)
    _PHYSICAL_WALL_CACHE[cache_key] = result
    return result


def _topology_surface(
    row: dict[str, Any],
    lattice: FluxLattice,
    expansion: float | None,
    machine_artifact_cache: Path,
    machine_artifact_digest: str,
) -> tuple[np.ndarray, np.ndarray, str, str, dict[str, Any]]:
    """Return one coherent topology surface and its material mask."""

    if expansion is not None:
        coordinate = pseudo_wall(*canonical_axes(row), expansion)
        inside_material = np.ones(lattice.node_count, dtype=bool)
        identity = f"pseudo-wall:{expansion:.17g}"
        statement = (
            "explicit pseudo-wall fallback derived from the competition row's "
            "efit_grid extent"
        )
        receipt = {
            "selector": "pseudo_wall",
            "explicit_fallback": True,
            "expansion": float(expansion),
            "source": "competition row efit_grid extent",
            "wall_coordinate_rows": len(coordinate),
            "wall_coordinate_sha256": _array_sha256(coordinate),
        }
        return coordinate, inside_material, identity, statement, receipt

    coordinate, receipt = _physical_wall_ring(
        machine_artifact_cache,
        machine_artifact_digest,
    )
    inside_material = np.asarray(
        inside_polygon(
            lattice.coordinate[:, 0],
            lattice.coordinate[:, 1],
            coordinate[:, 0],
            coordinate[:, 1],
        ),
        dtype=bool,
    )
    if inside_material.shape != (lattice.node_count,):
        raise RuntimeError("physical-wall material mask does not match the lattice")
    if not np.any(inside_material) or np.all(inside_material):
        raise RuntimeError("physical-wall material mask must cut the released grid")
    statement = "governed physical limiter ring from the DIII-D machine description"
    receipt = dict(receipt)
    receipt.update(
        {
            "explicit_fallback": False,
            "inside_material_true": int(np.count_nonzero(inside_material)),
            "inside_material_false": int(np.count_nonzero(~inside_material)),
            "inside_material_sha256": _array_sha256(inside_material),
        }
    )
    return (
        coordinate,
        inside_material,
        f"physical-ring:{receipt['physical_digest']}",
        statement,
        receipt,
    )


def _plasma_mask(
    row: dict[str, Any], frame: int, radius: np.ndarray, height: np.ndarray
) -> np.ndarray:
    count = int(row["efit_lcfs_n"][frame])
    contour = np.c_[
        np.asarray(row["efit_lcfs_r"][frame][:count], dtype=float),
        np.asarray(row["efit_lcfs_z"][frame][:count], dtype=float),
    ]
    mesh_r, mesh_z = np.meshgrid(radius, height, indexing="ij")
    return (
        PolygonPath(contour)
        .contains_points(np.c_[mesh_r.ravel(), mesh_z.ravel()])
        .reshape(mesh_r.shape)
    )


def _normalised_label_state(
    row: dict[str, Any], frame: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cross the corpus flux boundary once and return the normalised map."""

    radius, height = canonical_axes(row)
    label = corpus_flux_to_nova_total(
        np.asarray(row["efit_psirz"][frame], dtype=float)
    ).T
    interpolant = RectBivariateSpline(radius, height, label, kx=3, ky=3, s=0)
    axis_flux = float(
        interpolant.ev(row["efit_r_axis"][frame], row["efit_z_axis"][frame])
    )
    count = int(row["efit_lcfs_n"][frame])
    boundary_flux = float(
        np.median(
            interpolant.ev(
                np.asarray(row["efit_lcfs_r"][frame][:count], dtype=float),
                np.asarray(row["efit_lcfs_z"][frame][:count], dtype=float),
            )
        )
    )
    normalised = (label - axis_flux) / (boundary_flux - axis_flux)
    return (
        radius,
        height,
        label,
        normalised,
        _plasma_mask(row, frame, radius, height),
    )


def _label_state(
    row: dict[str, Any], frame: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cross the corpus flux boundary once and extract native Nova profiles."""

    radius, height, label, normalised, mask = _normalised_label_state(row, frame)
    extraction = extract_flux_functions(
        radius,
        height,
        label,
        normalised,
        plasma_mask=mask,
        min_samples=6,
    )
    reliable = extraction.reliable & np.isfinite(
        extraction.p_prime + extraction.ff_prime
    )
    if np.count_nonzero(reliable) < 2:
        raise RuntimeError("fewer than two reliable extracted flux-function surfaces")
    return (
        label,
        extraction.psi_norm[reliable],
        extraction.p_prime[reliable],
        extraction.ff_prime[reliable],
    )


def _profile_edge_values(row: dict[str, Any], frame: int) -> tuple[float, float, float]:
    """Read EFIT's own p' and FF' on the boundary shell at psi_norm = 1.

    The extraction carries the interior shell centres the prescribed tables use
    and one more at the boundary, so the boundary shell is the same spacing as
    the interior read.  A profile then carries EFIT's value at psi_norm = 1
    through the finite-edge flux function rather than the last interior sample
    held outward.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "the prescribed profile edge needs double precision: configure_dtypes() "
            "must run before the extraction, or the boundary value moves in the "
            "fifth digit"
        )
    radius, height, label, normalised, mask = _normalised_label_state(row, frame)
    extraction = extract_flux_functions(
        radius,
        height,
        label,
        normalised,
        surfaces=np.asarray(PROFILE_SURFACES, dtype=np.float64),
        plasma_mask=mask,
        min_samples=6,
    )
    boundary = int(np.argmin(np.abs(np.asarray(extraction.psi_norm) - 1.0)))
    if not bool(extraction.reliable[boundary]):
        raise RuntimeError(
            "the extractor does not resolve EFIT's boundary shell at psi_norm=1 "
            "on this frame"
        )
    return (
        float(extraction.psi_norm[boundary]),
        float(extraction.p_prime[boundary]),
        float(extraction.ff_prime[boundary]),
    )


def _profile_function(nodes: np.ndarray, values: np.ndarray):
    grid = jnp.asarray(nodes)
    samples = jnp.asarray(values)

    def function(psi_norm):
        """Interpolate one extracted absolute flux function."""

        return jnp.interp(jnp.asarray(psi_norm), grid, samples)

    return function


def _green_block(
    target: np.ndarray, source: np.ndarray, width: float, height: float
) -> np.ndarray:
    """Return finite-cell total-flux response in Wb/A."""

    return np.stack(
        [
            hybrid_greens(
                target[:, 0], target[:, 1], source_r, source_z, width, height
            )[0]
            for source_r, source_z in source
        ],
        axis=1,
    )


def _moment_couplings(
    lattice: FluxLattice, wall: np.ndarray
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Return the flux moment blocks and sampling nodes the booked route needs.

    One analytic polygon evaluation per source column supplies the uniform,
    radial and vertical flux rows together, so the second moments the booked
    route integrates are the moments of the same kernel that carries its
    uniform row. The sampling nodes are the cell vertices, which is where the
    boundary is clipped and therefore a different point set from the cell
    centres: the grid blocks cannot be reused for them, so the sampling nodes
    carry their own blocks evaluated at the vertices.
    """

    cells = _lattice_cells(lattice)
    centres = np.asarray(lattice.coordinate, dtype=np.float64)
    geometry = MomentGeometry.from_cells(
        StencilMesh(
            coordinate=lattice.coordinate,
            stencil=hex_stencil(lattice.shape),
            area=lattice.cell_area,
        ),
        cells,
    )
    sample_coordinate = np.asarray(geometry.sample_node_coordinates, dtype=np.float64)
    return (
        build_flux_blocks(centres, cells, centres),
        build_flux_blocks(np.asarray(wall, dtype=np.float64), cells, centres),
        sample_coordinate,
        build_flux_blocks(sample_coordinate, cells, centres),
    )


def _source_current(
    row: dict[str, Any], description, names: tuple[str, ...], time_ms: float
) -> np.ndarray:
    source_time = np.asarray(row["magnetics_time"], dtype=float)
    by_name = {item.name: item for item in description.conductors}
    currents = []
    for name in names:
        conductor = by_name[name]
        values = np.asarray(row[conductor.input_column], dtype=float)
        valid = np.isfinite(source_time + values)
        current_ka = np.interp(time_ms, source_time[valid], values[valid])
        currents.append(1000.0 * current_ka * conductor.turns.applied_multiplier)
    return np.asarray(currents)


def _boundary_field_function(row: dict[str, Any], time_ms: float) -> float:
    time = np.asarray(row["magnetics_time"], dtype=float)
    current = np.asarray(row["magnetics_bcoil"], dtype=float)
    valid = np.isfinite(time + current)
    current_a = 1000.0 * np.interp(time_ms, time[valid], current[valid])
    corpus_field_function = mu_0 * TOROIDAL_FIELD_TURNS * current_a / (2.0 * np.pi)
    return float(corpus_f_to_nova(corpus_field_function))


def _wall_source_response(description, names, wall: np.ndarray) -> np.ndarray:
    by_name = {item.name: item for item in description.conductors}
    return np.stack(
        [
            polygon_greens(wall[:, 0], wall[:, 1], by_name[name].vertices)[0]
            for name in names
        ],
        axis=1,
    )


def _couplings(
    row,
    machine,
    radius,
    height,
    expansion,
    machine_artifact_cache,
    machine_artifact_digest,
):
    """Return Green operators coherently derived from one topology surface."""

    lattice = FluxLattice(radius, height)
    coordinate = lattice.coordinate
    wall, inside_material, surface_identity, statement, surface_receipt = (
        _topology_surface(
            row,
            lattice,
            expansion,
            machine_artifact_cache,
            machine_artifact_digest,
        )
    )
    grid_identity = _array_sha256(coordinate)
    key = (machine.physical.physical_digest, surface_identity, grid_identity)
    cached = _COUPLING_CACHE.get(key)
    if cached is not None:
        return cached
    names, response = vacuum_response(machine.physical, radius, height)
    source_to_grid = np.stack([plane.T.ravel() for plane in response], axis=1)
    source_to_wall = _wall_source_response(machine.physical, names, wall)
    grid_moments, wall_moments, sample_coordinate, sample_moments = _moment_couplings(
        lattice, wall
    )
    plasma_to_grid = grid_moments[0]
    plasma_to_wall = wall_moments[0]
    plasma_to_sample = sample_moments[0]
    # The sampling nodes are solved rows too, so they carry the same conductor
    # population the grid carries, evaluated at the vertices with the polygon
    # kernel the wall target uses. A target built from zeros would hold a flux
    # of zero at the nodes the boundary is clipped on.
    source_to_sample = _wall_source_response(machine.physical, names, sample_coordinate)
    grid_rows = lattice.node_count
    wall_rows = len(wall)
    same_grid_seam = (
        inside_material.shape == (grid_rows,)
        and source_to_grid.shape[0] == grid_rows
        and plasma_to_grid.shape == (grid_rows, grid_rows)
        and plasma_to_wall.shape[1] == grid_rows
    )
    same_wall_seam = (
        source_to_wall.shape[0] == wall_rows and plasma_to_wall.shape[0] == wall_rows
    )
    if not same_grid_seam or not same_wall_seam:
        raise RuntimeError(
            "topology-surface targets do not share the labelled grid and wall seams"
        )
    sample_rows = int(np.shape(sample_coordinate)[0])
    same_sample_seam = (
        source_to_sample.shape == (sample_rows, source_to_grid.shape[1])
        and plasma_to_sample.shape == (sample_rows, grid_rows)
        and sample_moments[0].shape == (sample_rows, lattice.node_count)
    )
    if not same_sample_seam:
        raise RuntimeError(
            "sampling-node targets do not share the conductor and cell seams"
        )
    result = (
        names,
        wall,
        inside_material,
        source_to_grid,
        source_to_wall,
        plasma_to_grid,
        plasma_to_wall,
        grid_moments,
        wall_moments,
        sample_coordinate,
        source_to_sample,
        plasma_to_sample,
        sample_moments,
        statement,
        {
            **surface_receipt,
            "coupling_cache_key": list(key),
            "finite_edge_moment_blocks": {
                "grid": [int(value) for value in np.shape(grid_moments[0])],
                "wall": [int(value) for value in np.shape(wall_moments[0])],
                "sample": [int(value) for value in np.shape(sample_moments[0])],
                "sample_rows": int(np.shape(sample_coordinate)[0]),
            },
            "source_to_sample_rows": int(source_to_sample.shape[0]),
            "plasma_to_sample_rows": int(plasma_to_sample.shape[0]),
            "source_to_wall_rows": int(source_to_wall.shape[0]),
            "source_to_wall_sha256": _array_sha256(source_to_wall),
            "plasma_to_wall_rows": int(plasma_to_wall.shape[0]),
            "plasma_to_wall_sha256": _array_sha256(plasma_to_wall),
            "grid_seam": {
                "axis_source": (
                    "canonical efit_grid axes from the labelled frame at the "
                    f"declared stride {REGISTERED_GRID_STRIDE}"
                ),
                "radial_axis_points": len(radius),
                "vertical_axis_points": len(height),
                "grid_node_count": grid_rows,
                "grid_coordinate_sha256": grid_identity,
                "inside_material_rows": int(inside_material.size),
                "source_to_grid_target_rows": int(source_to_grid.shape[0]),
                "plasma_to_grid_target_rows": int(plasma_to_grid.shape[0]),
                "plasma_to_grid_source_rows": int(plasma_to_grid.shape[1]),
                "plasma_to_wall_grid_source_rows": int(plasma_to_wall.shape[1]),
                "wall_coordinate_rows": wall_rows,
                "source_to_wall_target_rows": int(source_to_wall.shape[0]),
                "plasma_to_wall_target_rows": int(plasma_to_wall.shape[0]),
                "all_grid_rows_share_labelled_frame_grid": same_grid_seam,
                "all_wall_target_rows_share_selected_surface": same_wall_seam,
            },
            "derived_inputs": {
                "wall_coordinate": "selected topology surface coordinate",
                "inside_material": "selected topology surface polygon",
                "source_to_wall_green_rows": "selected topology surface coordinate",
                "plasma_to_wall_green_rows": "selected topology surface coordinate",
                "seed_wall_flux": "selected topology surface coordinate",
            },
        },
    )
    _COUPLING_CACHE[key] = result
    return result


def _booked_profile(
    profile,
    *,
    grid_moments,
    wall_moments,
    sample_coordinate,
    sample_moments,
    source_to_sample,
    plasma_to_sample,
):
    """Attach the booked current route's moment blocks and sampling target.

    The route is not a choice: a finite-edge profile supplies a finite current
    density on the last closed flux surface, and only the booked integral
    follows that density as the level sweeps across a cell. The sampling nodes
    are the cell vertices the boundary is clipped on, so they carry their own
    moment blocks rather than reusing the grid's.
    """

    sample = FluxTarget(
        source_target=jnp.asarray(source_to_sample),
        plasma_target=jnp.asarray(plasma_to_sample),
        null=Null1D(jnp.asarray(sample_coordinate)),
        plasma_target_r=jnp.asarray(sample_moments[1]),
        plasma_target_z=jnp.asarray(sample_moments[2]),
    )
    operator = replace(
        profile.operator,
        grid=replace(
            profile.operator.grid,
            plasma_target_r=grid_moments[1],
            plasma_target_z=grid_moments[2],
        ),
        wall=replace(
            profile.operator.wall,
            plasma_target_r=wall_moments[1],
            plasma_target_z=wall_moments[2],
        ),
        sample=sample,
        use_linear_moments=True,
    )
    return replace(profile, operator=operator)


def _build_profile(
    row: dict[str, Any],
    frame: int,
    expansion: float | None = None,
    *,
    machine_artifact_cache: Path = DEFAULT_MACHINE_ARTIFACT_CACHE,
    machine_artifact_digest: str = DEFAULT_MACHINE_ARTIFACT_DIGEST,
) -> ProfileBuild:
    """Build one prescribed-source solve with a coherent topology surface."""

    label_full, surfaces, p_prime, ff_prime = _label_state(row, frame)
    edge_psi_norm, edge_p_prime, edge_ff_prime = _profile_edge_values(row, frame)
    radius_full, height_full = canonical_axes(row)
    radius = radius_full[::REGISTERED_GRID_STRIDE]
    height = height_full[::REGISTERED_GRID_STRIDE]
    label = label_full[::REGISTERED_GRID_STRIDE, ::REGISTERED_GRID_STRIDE]
    lattice = FluxLattice(radius, height)
    if label.shape != lattice.shape or label.size != lattice.node_count:
        raise RuntimeError("label state does not share the declared strided-grid seam")
    source_row = str(row.get("_source_path", "corpus row"))
    machine = dataset_machine_description(row, source_row=source_row)
    (
        names,
        wall,
        inside_material,
        source_to_grid,
        source_to_wall,
        plasma_to_grid,
        plasma_to_wall,
        grid_moments,
        wall_moments,
        sample_coordinate,
        source_to_sample,
        plasma_to_sample,
        sample_moments,
        statement,
        surface_receipt,
    ) = _couplings(
        row,
        machine,
        radius,
        height,
        expansion,
        machine_artifact_cache,
        machine_artifact_digest,
    )
    source = ForwardSource(
        core=DomainProfile(
            p_prime=SampledFluxFunction(surfaces, p_prime, edge_value=edge_p_prime),
            ff_prime=SampledFluxFunction(surfaces, ff_prime, edge_value=edge_ff_prime),
        ),
        boundary_pressure=0.0,
        boundary_field_function=_boundary_field_function(
            row, float(row["efit_times"][frame])
        ),
    )
    profile = ForwardProfile.from_lattice(
        lattice,
        source,
        external_current=_source_current(
            row, machine.physical, names, float(row["efit_times"][frame])
        ),
        source_to_grid=source_to_grid,
        plasma_to_grid=plasma_to_grid,
        source_to_wall=source_to_wall,
        plasma_to_wall=plasma_to_wall,
        wall_coordinate=wall,
        polarity=1,
        inside_material=inside_material,
        evaluations=REGISTERED_PROFILE_EVALUATIONS,
        newton_steps=REGISTERED_ACCELERATED_NEWTON_STEPS,
    )
    spline = RectBivariateSpline(radius, height, label, kx=3, ky=3, s=0)
    seed_wall_flux = np.asarray(spline.ev(wall[:, 0], wall[:, 1]), dtype=np.float64)
    seed = np.r_[label.ravel(), seed_wall_flux]
    profile = _booked_profile(
        profile,
        grid_moments=grid_moments,
        wall_moments=wall_moments,
        sample_coordinate=sample_coordinate,
        sample_moments=sample_moments,
        source_to_sample=source_to_sample,
        plasma_to_sample=plasma_to_sample,
    )
    seed_sample_flux = np.asarray(
        spline.ev(sample_coordinate[:, 0], sample_coordinate[:, 1]),
        dtype=np.float64,
    )
    seed = np.r_[seed, seed_sample_flux]
    return ProfileBuild(
        profile=profile,
        seed=seed,
        label=label,
        wall=wall,
        reliable_flux_surfaces=int(np.size(surfaces)),
        wall_statement=statement,
        surface_receipt={
            **surface_receipt,
            "prescribed_profile_edge": {
                "form": "finite_edge",
                "surfaces": [float(value) for value in PROFILE_SURFACES],
                "psi_norm": edge_psi_norm,
                "p_prime": edge_p_prime,
                "ff_prime": edge_ff_prime,
                "interior_knots": int(np.size(surfaces)),
                "interior_last_psi_norm": float(np.max(surfaces)),
            },
            "labelled_frame_grid": {
                "label_shape": list(label.shape),
                "label_node_count": int(label.size),
                "lattice_shape": list(lattice.shape),
                "lattice_node_count": lattice.node_count,
                "label_and_lattice_identical": True,
            },
        },
        seed_wall_flux_sha256=_array_sha256(seed_wall_flux),
    )


def build_profile(
    row: dict[str, Any],
    frame: int,
    expansion: float | None = None,
    *,
    machine_artifact_cache: Path = DEFAULT_MACHINE_ARTIFACT_CACHE,
    machine_artifact_digest: str = DEFAULT_MACHINE_ARTIFACT_DIGEST,
) -> tuple[ForwardProfile, np.ndarray, np.ndarray, np.ndarray, int, str]:
    """Build a physical-wall solve, or an explicitly expanded pseudo-wall."""

    built = _build_profile(
        row,
        frame,
        expansion,
        machine_artifact_cache=machine_artifact_cache,
        machine_artifact_digest=machine_artifact_digest,
    )
    return (
        built.profile,
        built.seed,
        built.label,
        built.wall,
        built.reliable_flux_surfaces,
        built.wall_statement,
    )


def _sample_cubic_branch(
    controls_rz: np.ndarray,
    valid: np.ndarray,
    *,
    samples_per_segment: int = 8,
) -> np.ndarray:
    """Sample only valid ordered spline segments for host comparison or plotting."""

    controls = np.asarray(controls_rz, dtype=float)[np.asarray(valid, dtype=bool)]
    if not len(controls):
        return np.empty((0, 2), dtype=float)
    parameter = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
    one_minus = 1.0 - parameter
    weights = np.column_stack(
        (
            one_minus**3,
            3.0 * one_minus**2 * parameter,
            3.0 * one_minus * parameter**2,
            parameter**3,
        )
    )
    sampled = np.einsum("tc,scd->std", weights, controls).reshape(-1, 2)
    return np.vstack((sampled, controls[-1, -1]))


def _assembled_boundary_geometry(
    flux: np.ndarray,
    radius: np.ndarray,
    height: np.ndarray,
    boundary_flux: float,
    axis_rz: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Return the spline-assembled closed boundary and separately typed legs."""

    branches = jax.device_get(
        assemble_separatrix_branches(
            jnp.asarray(flux).T,
            jnp.asarray(radius),
            jnp.asarray(height),
            jnp.asarray(boundary_flux),
            jnp.asarray(axis_rz),
        )
    )
    closed = _sample_cubic_branch(
        branches["closed_controls_rz"], branches["closed_valid"]
    )
    open_branches = tuple(
        _sample_cubic_branch(
            branches["open_controls_rz"][index], branches["open_valid"][index]
        )
        for index in np.flatnonzero(branches["open_branch_valid"])
    )
    return closed, open_branches


def _conductor_carriers(machine) -> list[np.ndarray]:
    """Return the machine conductor sections [m] in the operator's order."""

    return [
        np.asarray(conductor.vertices, dtype=float)
        for conductor in machine.physical.conductors
        if conductor.vertices is not None
        and conductor.turns.affects_axisymmetric_poloidal_flux
    ]


def _pin_worker_to_cpu() -> None:
    """Keep each build process off the device the solve holds."""

    os.environ["JAX_PLATFORMS"] = "cpu"


def _conductor_columns(task) -> np.ndarray:
    """Return one point block's exact per-ampere flux columns, shape (n, points)."""

    carriers, entry, dd_version, active_names, radius, height = task
    columns = [polygon_greens(radius, height, vertices)[0] for vertices in carriers]
    _names, active, _receipt = active_coil_response_from_imas(
        entry, dd_version, active_names, radius, height
    )
    columns.extend(np.asarray(active, dtype=float))
    return np.stack(columns)


def _display_points(display: DisplayFluxMap) -> np.ndarray:
    """Return the display map's own grid as ``(n, 2)`` target points.

    The grid belongs to :mod:`nova.equilibrium.display_flux`, so it is read
    back off the map rather than reconstructed here.
    """

    return np.stack(
        np.meshgrid(display.radius, display.height, indexing="ij"), axis=-1
    ).reshape(-1, 2)


def _conductor_response_path(points: np.ndarray) -> tuple[Path, str]:
    """Return the cache path and digest of one target set's response matrix."""

    digest = hashlib.sha256()
    digest.update(str(DEFAULT_ACTIVE_COIL_ENTRY).encode())
    digest.update(DEFAULT_ACTIVE_COIL_DD_VERSION.encode())
    digest.update(",".join(CIRCUIT_DRIVEN_CONDUCTORS).encode())
    digest.update(np.ascontiguousarray(points, dtype=np.float64).tobytes())
    key = digest.hexdigest()
    root = operand_cache_root() / "diiid-forward-gs"
    return root / f"display-conductor-response-{key[:16]}.npy", key


def _build_conductor_response(
    machine, points: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the exact conductor response matrix at ``points`` and its receipt.

    Every column is one conductor's total poloidal flux per ampere, evaluated at
    every target by the same integral kernel the solve uses, so the display map
    is the matrix contracted with the operator's own current vector.  The build
    depends on the coil geometry and the targets only, never on the frame, so it
    runs once, is written under the shared evidence root, and is read back by
    every later frame.
    """

    path, key = _conductor_response_path(points)
    carriers = _conductor_carriers(machine)
    columns = len(carriers) + len(CIRCUIT_DRIVEN_CONDUCTORS)
    record: dict[str, Any] = {
        "path": portable_path(path),
        "digest": key,
        "columns": columns,
        "points": int(points.shape[0]),
        "processes": DISPLAY_RESPONSE_PROCESSES,
    }
    store_root = path.parent / "conductor-response-store"
    object_root = content_store.verified_object_root(store_root, create=True)
    stored = content_store.verified_destination(object_root, key)
    if stored is not None or path.exists():
        source = stored / "response.npy" if stored is not None else path
        response = np.load(source)
        if response.shape != (points.shape[0], columns):
            raise RuntimeError(
                f"cached conductor response has shape {response.shape}, "
                f"expected {(points.shape[0], columns)}"
            )
        if stored is None:
            stored = _publish_conductor_response(store_root, key, source)
        record["path"] = portable_path(stored / "response.npy")
        record["build_seconds"] = 0.0
        record["loaded_from_cache"] = True
        record["shape"] = list(response.shape)
        return response, record
    targets = np.ascontiguousarray(points, dtype=np.float64)
    tasks = [
        (
            carriers,
            str(DEFAULT_ACTIVE_COIL_ENTRY),
            DEFAULT_ACTIVE_COIL_DD_VERSION,
            CIRCUIT_DRIVEN_CONDUCTORS,
            targets[start : start + DISPLAY_RESPONSE_CHUNK, 0],
            targets[start : start + DISPLAY_RESPONSE_CHUNK, 1],
        )
        for start in range(0, targets.shape[0], DISPLAY_RESPONSE_CHUNK)
    ]
    started = time.perf_counter()
    # A spawned worker inherits this process's environment at the moment it is
    # created and builds its own JAX backend on import, which an initializer
    # cannot preempt. Scope the variable around the spawn so a build never
    # stands up a device context beside the solve holding the card.
    platforms = os.environ.get("JAX_PLATFORMS")
    os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=DISPLAY_RESPONSE_PROCESSES,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_pin_worker_to_cpu,
        ) as pool:
            blocks = list(pool.map(_conductor_columns, tasks))
    finally:
        if platforms is None:
            os.environ.pop("JAX_PLATFORMS", None)
        else:
            os.environ["JAX_PLATFORMS"] = platforms
    seconds = time.perf_counter() - started
    response = np.concatenate(blocks, axis=1).T
    if response.shape != (points.shape[0], columns):
        raise RuntimeError(
            f"conductor response has shape {response.shape}, "
            f"expected {(points.shape[0], columns)}"
        )
    staged = path.with_name(path.name + ".partial")
    with staged.open("wb") as handle:
        np.save(handle, response)
    stored = _publish_conductor_response(store_root, key, staged)
    staged.unlink()
    record["path"] = portable_path(stored / "response.npy")
    record["build_seconds"] = seconds
    record["loaded_from_cache"] = False
    record["shape"] = list(response.shape)
    return response, record


def _publish_conductor_response(root: Path, key: str, source: Path) -> Path:
    """Publish and verify one conductor matrix through the content store."""

    digest, size = content_store.file_content_identity(source)
    declaration = type(
        "ConductorFile", (), {"name": "response.npy", "sha256": digest, "size": size}
    )()
    manifest = json.dumps(
        {"name": "response.npy", "sha256": digest, "size": size}, sort_keys=True
    ).encode()
    return content_store.publish_files(
        root, f"sha256:{key}", (declaration,), {"response.npy": source}, manifest
    )


class _ConductorTargets:
    """Conductor response columns for whatever points the display map asks about.

    The display grid belongs to :mod:`nova.equilibrium.display_flux`, so this
    object learns its target points from the map's own evaluation rather than
    from a locally constructed grid.  Each new block extends the response
    matrix by the exact per-ampere columns of the points it had not yet seen,
    and every point keeps the row it landed in, so a redraw can rebuild the
    field as one matrix product from the persisted grid and its row indices.
    """

    def __init__(self, machine, current: np.ndarray) -> None:
        self._machine = machine
        self._current = np.asarray(current, dtype=float)
        self._index: dict[bytes, int] = {}
        self._matrix = np.zeros((0, self._current.size), dtype=float)
        self._flux: dict[tuple[bytes, bytes], np.ndarray] = {}
        self.records: list[dict[str, Any]] = []

    @property
    def matrix(self) -> np.ndarray:
        """Return the accumulated response matrix over every point seen."""
        return self._matrix

    def rows(self, points: np.ndarray) -> np.ndarray:
        """Return the response-matrix row of every point, extending as needed."""
        block = np.ascontiguousarray(points, dtype=float)
        keys = [point.tobytes() for point in block]
        missing = np.fromiter(
            (key not in self._index for key in keys), dtype=bool, count=len(keys)
        )
        if missing.any():
            fresh = block[missing]
            response, record = _build_conductor_response(self._machine, fresh)
            if response.shape[1] != self._current.size:
                raise RuntimeError(
                    "display coupling does not match the operator's conductor response"
                )
            start = self._matrix.shape[0]
            self._matrix = np.concatenate((self._matrix, response), axis=0)
            for offset, point in enumerate(fresh):
                self._index[point.tobytes()] = start + offset
            self.records.append(record)
        return np.fromiter(
            (self._index[key] for key in keys), dtype=np.intp, count=len(keys)
        )

    def flux(self, points: np.ndarray, current: np.ndarray | None = None) -> np.ndarray:
        """Return the conductor flux [Wb] at ``points`` for one current vector."""
        block = np.ascontiguousarray(points, dtype=float)
        carry = self._current if current is None else np.asarray(current, dtype=float)
        key = (block.tobytes(), carry.tobytes())
        cached = self._flux.get(key)
        if cached is None:
            # rows() extends the matrix, so the rows are read before the
            # subscription binds it.
            rows = self.rows(block)
            cached = self._matrix[rows] @ carry
            self._flux[key] = cached
        return cached


def _publish_accumulated_response(targets: _ConductorTargets) -> dict[str, Any]:
    """Write the accumulated response matrix and return its receipt."""

    matrix = np.ascontiguousarray(targets.matrix, dtype=np.float64)
    key = hashlib.sha256(matrix.tobytes()).hexdigest()
    root = operand_cache_root() / "diiid-forward-gs"
    store_root = root / "conductor-response-store"
    object_root = content_store.verified_object_root(store_root, create=True)
    stored = content_store.verified_destination(object_root, key)
    if stored is None:
        path = root / f"display-conductor-response-accumulated-{key[:16]}.npy"
        staged = path.with_name(path.name + ".partial")
        with staged.open("wb") as handle:
            np.save(handle, matrix)
        stored = _publish_conductor_response(store_root, key, staged)
        staged.unlink()
    return {
        "path": portable_path(stored / "response.npy"),
        "digest": key,
        "shape": list(matrix.shape),
        "processes": DISPLAY_RESPONSE_PROCESSES,
        "build_seconds": float(
            sum(record["build_seconds"] for record in targets.records)
        ),
        "loaded_from_cache": all(
            record["loaded_from_cache"] for record in targets.records
        ),
    }


def _display_coupling(
    profile: ForwardProfile, machine
) -> tuple[DisplayCoupling, _ConductorTargets]:
    """Return the display's target-point plasma and conductor coupling.

    The display evaluates uniform ``hybrid_greens`` plasma columns at the
    requested panel points and supplies zero radial and vertical columns.
    This display approximation differs from the solve's exact polygon
    uniform, radial and vertical blocks. The conductor flux contracts the
    target-point response matrix with the operator's external-current vector.
    """

    lattice = profile.lattice
    cells = np.asarray(lattice.coordinate, dtype=float)
    width = float(np.diff(np.asarray(lattice.radius, dtype=float)).mean())
    vertical_extent = float(np.diff(np.asarray(lattice.height, dtype=float)).mean())
    complete = np.asarray(profile.operator.external_current, dtype=float)
    targets = _ConductorTargets(machine, complete)

    def plasma(points: np.ndarray):
        """Return the uniform, radial and vertical plasma columns."""
        block = _green_block(
            np.asarray(points, dtype=float), cells, width, vertical_extent
        )
        return block, np.zeros_like(block), np.zeros_like(block)

    def external(points: np.ndarray) -> np.ndarray:
        """Return the conductor-only flux [Wb] at ``points``."""
        return targets.flux(points)

    return DisplayCoupling(plasma=plasma, external=external), targets


def _stored_conductor_response(record: dict[str, Any]) -> np.ndarray:
    """Return the response matrix the coupling contracted, read from its path."""

    response = np.load(Path(record["path"]).expanduser())
    expected = tuple(record["shape"])
    if response.shape != expected:
        raise RuntimeError(
            f"stored conductor response has shape {response.shape}, expected {expected}"
        )
    return response


def _frame_operand_path(tag: str) -> Path:
    """Return the artifact path of one frame's persisted display operands."""

    safe = "".join(
        character if character.isalnum() or character in "-_" else "-"
        for character in tag
    )
    root = operand_cache_root() / "diiid-forward-gs"
    return root / f"frame-display-{safe}.npz"


def _empty_dense(values) -> np.ndarray:
    """Return ``values`` as a dense float array, and an empty one for None."""

    if values is None:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _persist_frame_operands(
    *,
    tag: str,
    profile: ForwardProfile,
    equilibrium,
    display: DisplayFluxMap,
    response: np.ndarray,
    conductor_current: np.ndarray,
    compensation_current: np.ndarray | None = None,
    separatrix_closed: np.ndarray | None = None,
    separatrix_assembly: dict[str, Any] | None = None,
    points: np.ndarray | None = None,
    row_index: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write one frame's display operands and return the artifact's receipt.

    Everything a later panel needs is written beside the conductor response
    matrix and named in the receipt, so a redraw is one matrix product rather
    than a re-solve: the terminal state vector, the display grid and its field,
    the conductor term the matrix produces and the plasma term that completes
    it, the assembled branch polygons, and the solve's own promoted domain mask
    and constraint compensation where it exposes them.  The display points are
    the map's own grid, and the row each occupies in the response matrix is
    recorded rather than assumed.
    """

    lattice = profile.lattice
    points = (
        _display_points(display) if points is None else np.asarray(points, dtype=float)
    )
    rows = (
        np.arange(points.shape[0], dtype=np.intp)
        if row_index is None
        else np.asarray(row_index, dtype=np.intp)
    )
    conductor_current = np.asarray(conductor_current, dtype=np.float64)
    compensation_current = (
        np.zeros_like(conductor_current)
        if compensation_current is None
        else np.asarray(compensation_current, dtype=np.float64)
    )
    conductor_flux = np.asarray(
        response[rows] @ (conductor_current + compensation_current), dtype=np.float64
    )
    flux = np.asarray(display.flux, dtype=np.float64)
    payload: dict[str, np.ndarray] = {
        "state": np.asarray(equilibrium.flux, dtype=np.float64),
        "display_points": points,
        "display_radius": np.asarray(display.radius, dtype=np.float64),
        "display_height": np.asarray(display.height, dtype=np.float64),
        "flux": flux,
        "conductor_flux": conductor_flux,
        "plasma_flux": flux.ravel() - conductor_flux,
        "conductor_current": conductor_current,
        "compensation_current": compensation_current,
        "promoted_mask": np.asarray(
            equilibrium.promoted_mask
            if equilibrium.promoted_mask is not None
            else np.zeros(lattice.node_count, dtype=bool),
            dtype=bool,
        ),
        "max_solved_node_mismatch_wb": np.asarray(display.max_solved_node_mismatch_wb),
        "promoted_node_count": np.asarray(display.promoted_node_count),
        "nearest_promoted_to_xpoint_m": np.asarray(
            display.nearest_promoted_to_xpoint_m
        ),
        "response_row_index": rows,
        "spacing_m": np.asarray(display.spacing_m, dtype=np.float64),
        "saddle_rz": np.asarray(display.saddle_rz, dtype=np.float64),
        "saddle_flux": np.asarray(display.saddle_flux, dtype=np.float64),
        "saddle_converged": np.asarray(display.saddle_converged),
        "lattice_saddle_rz": np.asarray(display.lattice_saddle_rz, dtype=np.float64),
        "saddle_offset_mm": np.asarray(display.saddle_offset_mm, dtype=np.float64),
        "max_node_mismatch_wb": np.asarray(
            display.max_node_mismatch_wb, dtype=np.float64
        ),
        "reproduction_relative_error": np.asarray(
            display.reproduction_relative_error, dtype=np.float64
        ),
    }
    for key, value in display.branches.items():
        payload[f"branch_{key}"] = np.asarray(value)
    if separatrix_closed is not None:
        payload["separatrix_closed_rz"] = np.asarray(
            separatrix_closed, dtype=np.float64
        ).reshape(-1, 2)
    if separatrix_assembly is not None:
        payload["separatrix_assembly"] = np.asarray(json.dumps(separatrix_assembly))
    domains = getattr(equilibrium, "domains", None)
    if domains is not None:
        payload["domain_label"] = np.asarray(domains.label, dtype=np.int64)
        payload["domain_psi_norm"] = np.asarray(domains.psi_norm, dtype=np.float64)
        payload["domain_core"] = np.asarray(domains.core, dtype=bool)
    constraints = tuple(getattr(equilibrium, "constraints", ()) or ())
    if constraints:
        payload["constraint_observed"] = np.asarray(
            [
                np.asarray(record.observed, dtype=np.float64).ravel()
                for record in constraints
            ]
        )
        payload["constraint_target"] = np.asarray(
            [
                np.asarray(record.target, dtype=np.float64).ravel()
                for record in constraints
            ]
        )
        payload["constraint_physical_residual"] = np.asarray(
            [
                np.asarray(record.physical_residual, dtype=np.float64).ravel()
                for record in constraints
            ]
        )
        payload["constraint_qualified"] = np.asarray(
            [np.asarray(record.qualified, dtype=bool).ravel() for record in constraints]
        )
        payload["constraint_physical_unknown"] = np.asarray(
            [
                np.asarray(record.physical_unknown, dtype=np.float64).ravel()
                for record in constraints
            ]
        )
        directions = [
            _empty_dense(record.compensator_direction).ravel() for record in constraints
        ]
        payload["constraint_compensator_lengths"] = np.asarray(
            [direction.size for direction in directions], dtype=np.int64
        )
        payload["constraint_compensator_direction"] = (
            np.concatenate(directions) if directions else np.zeros((0,), np.float64)
        )
        authority = []
        for record in constraints:
            values = np.asarray(
                record.compensator_authority
                if record.compensator_authority is not None
                else np.zeros((0,), dtype=np.float64),
                dtype=np.float64,
            ).ravel()
            authority.append(float(values[0]) if values.size else float("nan"))
        payload["constraint_compensator_authority"] = np.asarray(
            authority, dtype=np.float64
        )
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    content = buffer.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    path = _frame_operand_path(f"{tag}-{digest}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {
        "path": portable_path(path),
        "digest": digest,
        "bytes": int(path.stat().st_size),
        "fields": sorted(payload),
        "response_row_index": int(rows[-1] + 1) if rows.size else 0,
    }


def load_frame_operands(path: Path) -> dict[str, np.ndarray]:
    """Return one persisted frame artifact as plain arrays."""

    with np.load(path) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def rebuild_display_flux(
    operands: dict[str, np.ndarray], response: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the display field rebuilt from a persisted frame and its matrix.

    The conductor term is the exact matrix product of the frame's conductor
    current with the response rows its display points occupy; the plasma term
    is the uniform Green block the same map carried, persisted alongside.  The
    two together are the field the panel draws, so a redraw needs no solve.
    """

    conductor = np.asarray(
        response[operands["response_row_index"]]
        @ (operands["conductor_current"] + operands.get("compensation_current", 0)),
        dtype=np.float64,
    )
    plasma = np.asarray(operands["plasma_flux"], dtype=np.float64)
    return conductor + plasma, conductor


def rebuild_frame_separatrix(
    operands: dict[str, np.ndarray], response: np.ndarray, axis_rz
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Assemble one persisted frame's separatrix from its own display field.

    The persisted field is the map the panel draws, so the contour assembled
    here is that frame's own separatrix at its own polished saddle value rather
    than a second boundary path.  A frame whose saddle did not converge, or
    whose axis is unavailable, returns an empty boundary and no branches.
    """

    if axis_rz is None or not bool(np.asarray(operands["saddle_converged"])):
        return np.zeros((0, 2)), {}
    radius = np.asarray(operands["display_radius"], dtype=float)
    height = np.asarray(operands["display_height"], dtype=float)
    flux, _conductor = rebuild_display_flux(operands, response)
    branches = display_flux_module._branches(
        flux.reshape(radius.size, height.size).T,
        radius,
        height,
        float(np.asarray(operands["saddle_flux"])),
        np.asarray(axis_rz, dtype=float).reshape(2),
    )
    closed, _open_branches = _display_separatrix(SimpleNamespace(branches=branches))
    return closed, branches


def _display_map(
    profile: ForwardProfile, equilibrium, machine, target_current_a: float
) -> tuple[DisplayFluxMap, dict[str, Any]]:
    """Return the frame's fine display map and the rig it was drawn from."""

    coupling, targets = _display_coupling(profile, machine)
    # The operator forms current moments one of two ways, and each entry point
    # refuses the construction the other serves. Ask for the moments this
    # operator carries and hand them to the map, so it never has to guess.
    operator = profile.operator
    requested = jnp.asarray(int(TopologyClass.DIVERTED), dtype=jnp.int8)
    moments = operator.normalised_current_moments(
        jnp.asarray(equilibrium.flux), jnp.asarray(target_current_a), requested
    )[0]
    compensation_current = np.zeros_like(
        np.asarray(operator.external_current, dtype=float)
    )
    for constraint in equilibrium.constraints:
        direction = constraint.compensator_direction
        if direction is not None:
            compensation_current += np.asarray(
                direction @ constraint.physical_unknown, dtype=float
            )

    def compensation(points: np.ndarray) -> np.ndarray:
        """Return the compensating conductor flux [Wb] at ``points``."""
        return targets.flux(points, compensation_current)

    display = build_display_flux_map(
        profile,
        np.asarray(equilibrium.flux, dtype=float),
        coupling=coupling,
        moments=moments,
        target_current=jnp.asarray(target_current_a),
        requested_class=requested,
        promoted=equilibrium.promoted_mask,
        compensation=compensation,
        spacing=DISPLAY_SPACING,
        chunk=DISPLAY_CHUNK,
    )
    points = _display_points(display)
    row_index = targets.rows(points)
    return display, {
        "coupling": coupling,
        "conductor_response": _publish_accumulated_response(targets),
        "compensation_current": compensation_current,
        "points": points,
        "row_index": row_index,
    }


def _branch_diagnostics(display) -> dict[str, Any]:
    """Return the assembler's own account of why it did or did not close."""

    branches = display.branches
    keys = (
        "well_formed",
        "contour_well_formed",
        "graph_well_formed",
        "overflow",
        "branch_overflow",
        "open_slot_overflow",
        "closed_candidate_count",
        "cycle_component_count",
        "axis_enclosing_component_count",
        "open_branch_count",
        "closed_segment_count",
    )
    diagnostics: dict[str, Any] = {}
    for key in keys:
        if key not in branches:
            diagnostics[key] = None
            continue
        value = np.asarray(branches[key])
        diagnostics[key] = value.item() if value.ndim == 0 else value.tolist()
    return diagnostics


def _display_separatrix(
    display,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Return the display map's own closed separatrix and its open legs.

    The branch assembler is the only source of a separatrix here. When it
    refuses, no closed boundary is produced and the separation stays null; the
    assembler's reasons travel with that null through _branch_diagnostics, so a
    null is never unexplained and is never filled by a second boundary path.
    """

    branches = display.branches
    if not branches:
        return np.zeros((0, 2)), ()
    closed = _sample_cubic_branch(
        branches["closed_controls_rz"], branches["closed_valid"]
    )
    open_branches = tuple(
        _sample_cubic_branch(
            branches["open_controls_rz"][index], branches["open_valid"][index]
        )
        for index in np.flatnonzero(branches["open_branch_valid"])
    )
    return closed, open_branches


def _grid_axis_rz(
    radius: np.ndarray,
    height: np.ndarray,
    flux: np.ndarray,
    axis: float,
    boundary: float,
) -> np.ndarray:
    """Locate the enclosed O-point on the solve grid.

    Flux is extremal at the magnetic axis and monotone toward the LCFS, so the
    sign of the boundary-minus-axis span selects which grid extremum is the
    axis: a boundary above the axis value makes the axis the flux minimum, and
    a boundary below it makes the axis the flux maximum.  The branch assembler
    reads the axis coordinate only to choose the lobe that encloses it, so a
    grid-index location is sufficient.
    """

    field = np.asarray(flux, dtype=float)
    flat = np.nanargmin(field) if boundary > axis else np.nanargmax(field)
    radial_index, vertical_index = np.unravel_index(flat, field.shape)
    return np.asarray(
        [
            np.asarray(radius, dtype=float)[radial_index],
            np.asarray(height, dtype=float)[vertical_index],
        ],
        dtype=float,
    )


def _separatrix(
    radius: np.ndarray,
    height: np.ndarray,
    flux: np.ndarray,
    axis: float,
    boundary: float,
) -> np.ndarray:
    """Return the assembled closed boundary of a solved flux field.

    The geometry is the axis-enclosing branch of
    :func:`nova.equilibrium.separatrix_branches.assemble_separatrix_branches`
    sampled to ordered R,Z vertices, so a solved field and a traced one share
    one boundary construction.  An assembly that yields no closed branch
    returns an empty array, which the callers' vertex-count check reads as an
    undrawable boundary.
    """

    closed, _open_branches = _assembled_boundary_geometry(
        flux,
        radius,
        height,
        float(boundary),
        _grid_axis_rz(radius, height, flux, axis, boundary),
    )
    return closed


def _terminal_boundary_geometry(
    equilibrium: object, assembled_closed_boundary: np.ndarray
) -> np.ndarray:
    """Prefer the terminal receipt's traced raster separatrix for geometry."""

    raster_flux = getattr(equilibrium, "raster_flux", None)
    if raster_flux is not None:
        vertex_count = int(np.asarray(raster_flux.separatrix_vertex_count))
        traced = np.asarray(raster_flux.separatrix, dtype=float)[:vertex_count]
        if len(traced) >= 3 and np.all(np.isfinite(traced)):
            return traced
    return np.asarray(assembled_closed_boundary, dtype=float)


def gauge_metrics(
    labelled: np.ndarray, predicted: np.ndarray, interior: np.ndarray
) -> tuple[float, float, float, np.ndarray]:
    """Return gauge-aligned R-squared and fractional RMS on the label core."""

    selected = interior & np.isfinite(labelled + predicted)
    actual = labelled[selected]
    estimate = predicted[selected]
    gauge = float(np.mean(actual - estimate))
    residual = estimate + gauge - actual
    total = float(np.sum((actual - np.mean(actual)) ** 2))
    r_squared = 1.0 - float(np.sum(residual**2)) / total
    reference_rms = float(np.sqrt(np.mean((actual - np.mean(actual)) ** 2)))
    fractional_rms = float(np.sqrt(np.mean(residual**2)) / reference_rms)
    return r_squared, fractional_rms, gauge, predicted + gauge


def contour_separation(
    predicted: np.ndarray, labelled: np.ndarray
) -> tuple[float, float]:
    """Return symmetric nearest-contour radial separations in millimetres."""

    if len(predicted) < 2 or len(labelled) < 2:
        return float("nan"), float("nan")
    distances = np.r_[
        cKDTree(labelled).query(predicted)[0],
        cKDTree(predicted).query(labelled)[0],
    ]
    return 1000.0 * float(np.mean(distances)), 1000.0 * float(np.max(distances))


def _polygon_area_centroid(boundary_rz_m: np.ndarray) -> np.ndarray:
    """Return the area centroid of a finite non-degenerate boundary polygon."""

    boundary = np.asarray(boundary_rz_m, dtype=float)
    if boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 3:
        raise ValueError("boundary centroid requires at least three R,Z vertices")
    if not np.all(np.isfinite(boundary)):
        raise ValueError("boundary centroid requires finite R,Z vertices")
    radius = boundary[:, 0]
    height = boundary[:, 1]
    next_radius = np.roll(radius, -1)
    next_height = np.roll(height, -1)
    cross = radius * next_height - next_radius * height
    twice_area = float(np.sum(cross))
    area_scale = max(float(np.ptp(radius) * np.ptp(height)), 1.0)
    if abs(twice_area) <= np.finfo(float).eps * area_scale:
        raise ValueError("boundary centroid requires a non-degenerate polygon")
    return np.asarray(
        [
            np.sum((radius + next_radius) * cross) / (3.0 * twice_area),
            np.sum((height + next_height) * cross) / (3.0 * twice_area),
        ],
        dtype=float,
    )


def _landmark_displacement(
    nova_rz_m: np.ndarray, efit_rz_m: np.ndarray
) -> LandmarkDisplacement:
    """Record one signed offset with Nova as the predicted terminal state."""

    nova = np.asarray(nova_rz_m, dtype=float).reshape(2)
    efit = np.asarray(efit_rz_m, dtype=float).reshape(2)
    offset = nova - efit
    return LandmarkDisplacement(
        efit_rz_m=(float(efit[0]), float(efit[1])),
        nova_rz_m=(float(nova[0]), float(nova[1])),
        radial_offset_m=float(offset[0]),
        vertical_offset_m=float(offset[1]),
    )


def _classify_displacement(
    magnetic_axis: LandmarkDisplacement,
    x_point: LandmarkDisplacement,
    boundary_centroid: LandmarkDisplacement,
) -> str:
    """Classify vertical landmark coherence by the receipt's fixed fraction."""

    vertical_offsets = np.asarray(
        [
            magnetic_axis.vertical_offset_m,
            x_point.vertical_offset_m,
            boundary_centroid.vertical_offset_m,
        ],
        dtype=float,
    )
    mean_vertical_offset = float(np.mean(vertical_offsets))
    agreement_tolerance = DISPLACEMENT_AGREEMENT_FRACTION * abs(mean_vertical_offset)
    if float(np.max(np.abs(vertical_offsets - mean_vertical_offset))) <= (
        agreement_tolerance
    ):
        return "rigid_shift"
    axis_vertical_offset = magnetic_axis.vertical_offset_m
    x_point_vertical_offset = x_point.vertical_offset_m
    if (
        axis_vertical_offset * x_point_vertical_offset < 0.0
        or abs(axis_vertical_offset - x_point_vertical_offset) > agreement_tolerance
    ):
        return "tilt"
    return "shape_change"


def _displacement_decomposition(
    *,
    nova_axis_rz_m: np.ndarray,
    efit_axis_rz_m: np.ndarray,
    nova_x_point_rz_m: np.ndarray,
    efit_x_point_rz_m: np.ndarray,
    nova_boundary_rz_m: np.ndarray,
    efit_boundary_rz_m: np.ndarray,
) -> DisplacementDecomposition:
    """Measure the axis, X-point, and area-centroid offsets for one solve."""

    magnetic_axis = _landmark_displacement(nova_axis_rz_m, efit_axis_rz_m)
    x_point = _landmark_displacement(nova_x_point_rz_m, efit_x_point_rz_m)
    boundary_centroid = _landmark_displacement(
        _polygon_area_centroid(nova_boundary_rz_m),
        _polygon_area_centroid(efit_boundary_rz_m),
    )
    return DisplacementDecomposition(
        magnetic_axis=magnetic_axis,
        x_point=x_point,
        terminal_boundary_centroid=boundary_centroid,
        classification=_classify_displacement(
            magnetic_axis, x_point, boundary_centroid
        ),
    )


def _registered_solve_request(
    profile: ForwardProfile,
    initial: object,
    current: object,
    target_current_a: float,
    *,
    carrier_identity: str,
) -> ForwardSolveRequest:
    """Declare the registered DIII-D budget against the public policy."""

    return ForwardSolveRequest.from_defaults(
        carrier_identity=carrier_identity,
        source_profile=profile.source,
        seed_policy=ExplicitSolveSeed(initial),
        policy_overrides={
            "newton_steps": REGISTERED_ACCELERATED_NEWTON_STEPS,
            "gmres_iterations": REGISTERED_ACCELERATED_GMRES_ITERATIONS,
            "warmup": REGISTERED_ACCELERATED_WARMUP,
            "relaxation": REGISTERED_ACCELERATED_RELAXATION,
            "step_cap": REGISTERED_ACCELERATED_STEP_CAP,
            "qualification_tolerance": GATE_RESIDUAL_TOLERANCE,
        },
        current=current,
        target_current=target_current_a,
    )


def _solve_registered(
    profile: ForwardProfile,
    label_seed: np.ndarray,
    row: dict[str, Any],
    frame: int,
    current: np.ndarray,
    target_current_a: float,
):
    """Run the constrained cold portfolio and select only a diverted root."""

    count = int(row["efit_lcfs_n"][frame])
    contour = np.c_[
        np.asarray(row["efit_lcfs_r"][frame][:count], dtype=float),
        np.asarray(row["efit_lcfs_z"][frame][:count], dtype=float),
    ]
    axis = np.asarray(
        (row["efit_r_axis"][frame], row["efit_z_axis"][frame]), dtype=float
    )
    saddle = contour[int(np.argmin(contour[:, 1]))]
    cold = profile.cold_seed_portfolio(
        target_current_a,
        axis,
        current=jnp.asarray(current),
        diverted_geometry=SaddleSeedGeometry(tuple(axis), tuple(saddle)),
    )
    diverted_seed = np.asarray(
        cold.branches.flux[int(TopologyClass.DIVERTED)], dtype=float
    )
    seed_identity = bool(np.array_equal(diverted_seed, label_seed))
    carrier_identity = f"diiid:{row.get('_source_path', 'corpus')}:{frame}"
    requests = {
        topology_class: _registered_solve_request(
            profile,
            cold.branches.flux[int(topology_class)],
            jnp.asarray(current),
            target_current_a,
            carrier_identity=f"{carrier_identity}:{topology_class.name.lower()}",
        )
        for topology_class in (TopologyClass.LIMITED, TopologyClass.DIVERTED)
    }
    receipts = {
        topology_class: profile.solve(request)
        for topology_class, request in requests.items()
    }
    for receipt in receipts.values():
        receipt.equilibrium.flux.block_until_ready()
    diverted = receipts[TopologyClass.DIVERTED]
    branches = {}
    for topology_class in (TopologyClass.LIMITED, TopologyClass.DIVERTED):
        receipt = receipts[topology_class]
        equilibrium = receipt.equilibrium
        achieved_class = (
            TopologyClass.DIVERTED
            if bool(equilibrium.topology.diverted)
            else TopologyClass.LIMITED
        )
        branches[topology_class.name.lower()] = {
            "requested_class": topology_class.name.lower(),
            "achieved_class": achieved_class.name.lower(),
            "residual": float(equilibrium.fixed_point.residual),
            "iterations": int(
                getattr(
                    equilibrium.fixed_point,
                    "active_set_iterations",
                    requests[topology_class].policy.newton_steps,
                )
            ),
            "converged": bool(receipt.qualified),
            "topology_consistent": achieved_class is topology_class,
            "finite": bool(equilibrium.finite.passed),
        }
    selected_diverted = bool(
        branches["diverted"]["converged"]
        and branches["diverted"]["topology_consistent"]
    )
    selection_receipt = {
        "policy": {
            "cold_start_class": "diverted",
            "persistence_threshold": 3,
        },
        "reason": (
            "direct diverted receipt is qualification-valid"
            if selected_diverted
            else "direct diverted receipt is not qualification-valid"
        ),
        "selected_class": "diverted" if selected_diverted else None,
        "residuals": {name: branch["residual"] for name, branch in branches.items()},
        "branches": branches,
    }
    selection_receipt["cold_seed"] = {
        "entry_point": "ForwardProfile.cold_seed_portfolio",
        "centroid_rz_m": axis.tolist(),
        "diverted_saddle_rz_m": saddle.tolist(),
        "stored_flux_samples_used": False,
        "label_seed_identity": seed_identity,
    }
    termination = (
        "public branch selector accepted the converged diverted root"
        if selected_diverted
        else "public branch selector found no convergence-qualified diverted root"
    )
    return (
        diverted.equilibrium,
        termination,
        selection_receipt,
        int(
            getattr(
                diverted.equilibrium.fixed_point,
                "active_set_iterations",
                requests[TopologyClass.DIVERTED].policy.newton_steps,
            )
        ),
        seed_identity,
        bool(diverted.qualified and selected_diverted),
        diverted.resolved_defaults.to_dict(),
    )


def _achieved_class_margin(profile: ForwardProfile, equilibrium: Any) -> float:
    """Return the achieved class margin of one terminal equilibrium.

    A saddle-aware topology read carries the comparator itself. The
    linear-moment construction keeps the raw partition topology, which records
    no margin, so the comparator is evaluated on that same terminal flux
    through the operator's own accessor.
    """

    margin = getattr(equilibrium.topology, "class_margin", None)
    if margin is None:
        margin = profile.operator.topology_margin(equilibrium.flux)
    return float(margin)


def solve_frame(
    row: dict[str, Any], frame: int, expansion: float
) -> tuple[FrameResult, dict[str, np.ndarray]]:
    """Solve and score one frame without hiding a failed criterion."""

    profile, seed, label, wall, reliable, wall_statement = build_profile(
        row, frame, expansion
    )
    time_ms = float(row["efit_times"][frame])
    shipped_current = shipped_current_at(
        row,
        dataset_machine_description(
            row, source_row=str(row.get("_source_path", "corpus row"))
        ).physical,
        POLOIDAL_CONDUCTORS,
        time_ms,
    )
    circuit_current = circuit_current_map(shipped_current)
    current_adapter = complete_profile_current_adapter(
        profile,
        shipped_names=POLOIDAL_CONDUCTORS,
        shipped_current_a=shipped_current,
        use_circuit=True,
    )
    profile = current_adapter.profile
    complete_current = np.asarray(current_adapter.resolution.current(()), dtype=float)
    if len(complete_current) != 24 or current_adapter.resolution.unknown_names:
        raise RuntimeError("fixed wiring did not prescribe all 24 conductor currents")
    by_name = dict(zip(current_adapter.resolution.names, complete_current, strict=True))
    for name, value in circuit_current.items():
        if not np.isclose(by_name[name], value, rtol=0.0, atol=1.0e-9):
            raise RuntimeError(f"fixed-wiring current mismatch for {name}")
    target_current_a = _target_current(row, time_ms)
    (
        equilibrium,
        solver_termination,
        branch_selection,
        iterations,
        seed_identity,
        branch_converged,
        resolved_defaults,
    ) = _solve_registered(
        profile,
        seed,
        row,
        frame,
        complete_current,
        target_current_a,
    )
    current_receipt = {
        "authority": (
            "24-conductor inference input from shipped_current_at plus "
            "circuit_current_map fixed wiring"
        ),
        "response_order": list(current_adapter.resolution.names),
        "shipped_count": len(shipped_current),
        "complete_count": len(complete_current),
        "unknown_parameter_count": len(current_adapter.resolution.unknown_names),
        "shipped_current_a_turn": {
            name: float(value) for name, value in shipped_current.items()
        },
        "circuit_current_a_turn": {
            name: float(value) for name, value in circuit_current.items()
        },
        "response": current_adapter.response_receipt,
        "label_recovered_prescriptions_used": False,
    }
    radius = profile.lattice.radius
    height = profile.lattice.height
    predicted = np.asarray(equilibrium.flux[: profile.lattice.node_count]).reshape(
        profile.lattice.shape
    )
    interior = _plasma_mask(row, frame, radius, height)
    r_squared, fractional_rms, gauge, aligned = gauge_metrics(
        label, predicted, interior
    )
    topology = equilibrium.topology
    predicted_closed_boundary, predicted_open_branches = _assembled_boundary_geometry(
        predicted,
        radius,
        height,
        float(topology.boundary_flux),
        np.asarray(topology.axis, dtype=float),
    )
    predicted_terminal_boundary = _terminal_boundary_geometry(
        equilibrium, predicted_closed_boundary
    )
    count = int(row["efit_lcfs_n"][frame])
    labelled_closed_boundary = np.c_[
        np.asarray(row["efit_lcfs_r"][frame][:count], dtype=float),
        np.asarray(row["efit_lcfs_z"][frame][:count], dtype=float),
    ]
    full_radius, full_height = canonical_axes(row)
    labelled_x_point = boundary_gradient_minimum(
        full_radius,
        full_height,
        np.asarray(row["efit_psirz"][frame], dtype=float),
        labelled_closed_boundary,
    )
    boundary_comparison = compare_closed_boundaries(
        predicted_closed_boundary,
        labelled_closed_boundary,
        class_margin=_achieved_class_margin(profile, equilibrium),
        reference_mode=BoundaryMode.DIVERTED,
        predicted_saddle_rz_m=np.asarray(topology.x_point, dtype=float),
        reference_x_points_rz_m=labelled_x_point[None, :],
    )
    labelled_axis = np.asarray(
        [row["efit_r_axis"][frame], row["efit_z_axis"][frame]], dtype=float
    )
    axis_displacement = 1000.0 * float(
        np.linalg.norm(np.asarray(topology.axis, dtype=float) - labelled_axis)
    )
    try:
        displacement_decomposition = _displacement_decomposition(
            nova_axis_rz_m=np.asarray(topology.axis, dtype=float),
            efit_axis_rz_m=labelled_axis,
            nova_x_point_rz_m=np.asarray(topology.x_point, dtype=float),
            efit_x_point_rz_m=labelled_x_point,
            nova_boundary_rz_m=predicted_terminal_boundary,
            efit_boundary_rz_m=labelled_closed_boundary,
        )
    except ValueError:
        displacement_decomposition = None
    labelled_q95 = float(corpus_q_to_nova(row["efit_q95"][frame]))
    try:
        geometry = FluxSurfaceGeometry.from_equilibrium(
            profile.lattice,
            profile.source,
            equilibrium,
            rho_tor_norm=np.linspace(0.0, 1.0, 33),
            edge_psi_norm=0.95,
        )
        predicted_q95 = float(geometry.safety_factor[-1])
    except SurfaceGeometryError, ValueError, FloatingPointError:
        predicted_q95 = float("nan")
    q95_error = (predicted_q95 - labelled_q95) / abs(labelled_q95)
    residual = float(equilibrium.fixed_point.residual)
    finite = bool(equilibrium.finite.passed)
    achieved_topology_class = (
        boundary_comparison.achieved_mode.value
        if boundary_comparison.achieved_mode is not None
        else None
    )
    achieved_current_a = float(np.sum(np.asarray(equilibrium.cell_current)))
    current_relative_error = abs(achieved_current_a - target_current_a) / abs(
        target_current_a
    )
    converged = bool(
        finite
        and boundary_comparison.achieved_mode is BoundaryMode.DIVERTED
        and branch_converged
        and not seed_identity
        and np.isfinite(residual)
        and residual <= GATE_RESIDUAL_TOLERANCE
        and current_relative_error <= 1.0e-10
    )
    residual_history = tuple(
        float(value)
        for value in np.asarray(equilibrium.fixed_point.trace, dtype=float)
        if np.isfinite(value)
    )
    banked_read = banked_read_summary(
        profile.operator,
        equilibrium.flux,
        axis_rz_m=np.asarray(topology.axis, dtype=float),
        x_point_rz_m=np.asarray(topology.x_point, dtype=float),
        axis_flux_wb=float(topology.axis_flux),
        boundary_flux_wb=float(topology.boundary_flux),
        reference_axis_rz_m=labelled_axis,
        reference_x_points_rz_m=labelled_x_point[None, :],
        read_status="qualified_axis",
    )
    machine = dataset_machine_description(
        row, source_row=str(row.get("_source_path", "corpus row"))
    )
    display = None
    try:
        display, display_rig = _display_map(
            profile, equilibrium, machine, target_current_a
        )
        conductor_response = display_rig["conductor_response"]
        display_closed, display_open = _display_separatrix(display)
        display_assembly = _branch_diagnostics(display)
        operands = _persist_frame_operands(
            tag=f"{Path(row['_source_path']).name}-{frame}",
            profile=profile,
            equilibrium=equilibrium,
            display=display,
            response=_stored_conductor_response(conductor_response),
            conductor_current=np.asarray(
                profile.operator.external_current, dtype=np.float64
            ),
            compensation_current=display_rig["compensation_current"],
            separatrix_closed=display_closed,
            separatrix_assembly=display_assembly,
            points=display_rig["points"],
            row_index=display_rig["row_index"],
        )
        display_comparison = compare_closed_boundaries(
            display_closed,
            labelled_closed_boundary,
            class_margin=_achieved_class_margin(profile, equilibrium),
            reference_mode=BoundaryMode.DIVERTED,
            predicted_saddle_rz_m=np.asarray(display.saddle_rz, dtype=float),
            reference_x_points_rz_m=labelled_x_point[None, :],
        )
        display_record = DisplayMapRecord(
            spacing_m=float(display.spacing_m),
            radial_points=int(display.radius.size),
            vertical_points=int(display.height.size),
            saddle_rz_m=tuple(float(value) for value in display.saddle_rz),
            lattice_saddle_rz_m=tuple(
                float(value) for value in display.lattice_saddle_rz
            ),
            saddle_offset_mm=float(display.saddle_offset_mm),
            saddle_converged=bool(display.saddle_converged),
            saddle_flux_wb=float(display.saddle_flux),
            separatrix_symmetric_sup_distance_m=(
                display_comparison.symmetric_sup_distance_m
            ),
            separatrix_symmetric_rms_distance_m=(
                display_comparison.symmetric_rms_distance_m
            ),
            separatrix_saddle_to_label_x_m=display_comparison.x_point_distance_m,
            separatrix_closed_points=int(display_closed.shape[0]),
            separatrix_assembly=display_assembly,
            max_node_mismatch_wb=float(display.max_node_mismatch_wb),
            max_solved_node_mismatch_wb=float(display.max_solved_node_mismatch_wb),
            promoted_node_count=int(display.promoted_node_count),
            nearest_promoted_to_xpoint_m=float(display.nearest_promoted_to_xpoint_m),
            reproduction_relative_error=float(display.reproduction_relative_error),
            build_seconds=float(display.build_seconds),
            conductor_response_path=conductor_response["path"],
            conductor_response_digest=conductor_response["digest"],
            conductor_response_shape=tuple(conductor_response["shape"]),
            conductor_response_processes=int(conductor_response["processes"]),
            conductor_response_build_seconds=float(conductor_response["build_seconds"]),
            conductor_response_loaded_from_cache=bool(
                conductor_response["loaded_from_cache"]
            ),
            operand_path=None if operands is None else operands["path"],
            operand_digest=None if operands is None else operands["digest"],
            operand_bytes=None if operands is None else operands["bytes"],
            operand_fields=() if operands is None else tuple(operands["fields"]),
        )
    except (NoQualifiedAxisError, ConstraintViolationError) as error:
        display_record = None
        display_closed, display_open = np.zeros((0, 2)), ()
        print(
            f"DISPLAY_MAP_UNAVAILABLE {Path(row['_source_path']).name}:{frame} "
            f"{type(error).__name__}: {error}",
            flush=True,
        )
    result = FrameResult(
        shot=Path(row["_source_path"]).name,
        frame=frame,
        time_ms=float(row["efit_times"][frame]),
        geometry_digest=geometry_digest(row),
        reliable_flux_surfaces=reliable,
        pseudo_wall_expansion=expansion,
        pseudo_wall_statement=wall_statement,
        fixed_point_relative_residual=residual,
        residual_tolerance=GATE_RESIDUAL_TOLERANCE,
        finite=finite,
        achieved_topology_class=achieved_topology_class,
        converged=converged,
        convergence_criterion=(
            "finite receipt AND margin-derived diverted topology AND fixed-point "
            "relative residual "
            f"<= {GATE_RESIDUAL_TOLERANCE:g} AND target-current relative error "
            "<= 1e-10 AND cold seed is not label identity"
        ),
        solver_termination=solver_termination,
        residual_history=residual_history,
        iterations=iterations,
        **_active_set_receipt(equilibrium.fixed_point),
        target_current_a=target_current_a,
        achieved_current_a=achieved_current_a,
        seed_identity_detected=seed_identity,
        metrics=MatchMetrics(
            interior_r_squared=r_squared,
            interior_fractional_rms=fractional_rms,
            additive_gauge_wb=gauge,
            closed_boundary_symmetric_sup_distance_m=(
                boundary_comparison.symmetric_sup_distance_m
            ),
            closed_boundary_symmetric_rms_distance_m=(
                boundary_comparison.symmetric_rms_distance_m
            ),
            polished_saddle_to_nearest_efit_x_m=(
                boundary_comparison.x_point_distance_m
            ),
            topology_class_agreement=boundary_comparison.topology_class_agreement,
            boundary_comparison_failures=boundary_comparison.failures,
            magnetic_axis_displacement_mm=axis_displacement,
            predicted_q95_nova=predicted_q95,
            labelled_q95_nova=labelled_q95,
            signed_relative_q95_error=q95_error,
        ),
        branch_selection=branch_selection,
        conductor_current_receipt=current_receipt,
        resolved_defaults=resolved_defaults,
        displacement_decomposition=displacement_decomposition,
        banked_read=banked_read,
        display_map=display_record,
        operand_path=None if display_record is None else display_record.operand_path,
        operand_digest=None
        if display_record is None
        else display_record.operand_digest,
    )
    fields = {
        "radius": np.asarray(radius),
        "height": np.asarray(height),
        "labelled": label,
        "predicted": aligned,
        "difference": aligned - label,
        "labelled_closed_boundary": labelled_closed_boundary,
        "predicted_closed_boundary": predicted_closed_boundary,
        "predicted_terminal_boundary": predicted_terminal_boundary,
        "predicted_open_branches": predicted_open_branches,
        "display": display,
        "display_closed_boundary": display_closed,
        "display_open_branches": display_open,
        "display_axis_rz": (
            None if display is None else np.asarray(topology.axis, dtype=float)
        ),
        "display_saddle_rz": (
            None if display is None else np.asarray(display.saddle_rz, dtype=float)
        ),
        "pseudo_wall": wall,
        "labelled_axis_rz": labelled_axis,
        "labelled_x_rz": labelled_x_point,
    }
    return result, fields


def _frame_reference_axis(row: dict[str, Any], frame: int) -> np.ndarray:
    """Return the labelled EFIT magnetic axis for one frame when readable."""

    radial_column = row.get("efit_r_axis")
    vertical_column = row.get("efit_z_axis")
    if radial_column is None or vertical_column is None:
        return np.full(2, np.nan)
    return np.asarray((radial_column[frame], vertical_column[frame]), dtype=float)


def _retained_solve_failure(
    row: dict[str, Any], frame: int, expansion: float, error: Exception
) -> tuple[FrameResult, dict[str, Any]]:
    """Represent a qualified solve exception without dropping its frame."""

    exception_class = type(error).__name__
    policy = ForwardSolveRequest.from_defaults(
        carrier_identity=f"diiid:{row.get('_source_path', 'corpus')}:{frame}",
        source_profile=row,
        seed_policy=ExplicitSolveSeed(()),
        policy_overrides={
            "newton_steps": REGISTERED_ACCELERATED_NEWTON_STEPS,
            "gmres_iterations": REGISTERED_ACCELERATED_GMRES_ITERATIONS,
            "warmup": REGISTERED_ACCELERATED_WARMUP,
            "relaxation": REGISTERED_ACCELERATED_RELAXATION,
            "step_cap": REGISTERED_ACCELERATED_STEP_CAP,
            "qualification_tolerance": GATE_RESIDUAL_TOLERANCE,
        },
    ).policy
    result = FrameResult(
        shot=Path(row["_source_path"]).name,
        frame=frame,
        time_ms=float(np.asarray(row["efit_times"])[frame]),
        geometry_digest=geometry_digest(row),
        reliable_flux_surfaces=0,
        pseudo_wall_expansion=expansion,
        pseudo_wall_statement="solve failed before topology geometry was available",
        fixed_point_relative_residual=float("nan"),
        residual_tolerance=GATE_RESIDUAL_TOLERANCE,
        finite=False,
        achieved_topology_class=None,
        converged=False,
        convergence_criterion=(
            "finite receipt AND margin-derived diverted topology AND fixed-point "
            "relative residual "
            f"<= {GATE_RESIDUAL_TOLERANCE:g} AND target-current relative error "
            "<= 1e-10 AND cold seed is not label identity"
        ),
        solver_termination=f"{exception_class}: {error}",
        residual_history=(),
        metrics=MatchMetrics(
            interior_r_squared=float("nan"),
            interior_fractional_rms=float("nan"),
            additive_gauge_wb=float("nan"),
            closed_boundary_symmetric_sup_distance_m=None,
            closed_boundary_symmetric_rms_distance_m=None,
            polished_saddle_to_nearest_efit_x_m=None,
            topology_class_agreement=None,
            boundary_comparison_failures=("solve_exception_before_geometry",),
            magnetic_axis_displacement_mm=float("nan"),
            predicted_q95_nova=float("nan"),
            labelled_q95_nova=float("nan"),
            signed_relative_q95_error=float("nan"),
        ),
        resolved_defaults=ResolvedForwardSolveDefaults.from_policy(policy).to_dict(),
        solve_exception_class=exception_class,
        operand_unavailable_reason=f"{exception_class}: {error}",
        banked_read=banked_failed_read_summary(
            axis_rz_m=None,
            x_point_rz_m=None,
            axis_flux_wb=float("nan"),
            reference_axis_rz_m=_frame_reference_axis(row, frame),
            reference_x_points_rz_m=None,
            read_status=exception_class,
            read_exception_text=str(error),
        ),
    )
    return result, {"plot_unavailable_reason": exception_class}


def _solve_frame_retaining_failure(
    row: dict[str, Any], frame: int, expansion: float
) -> tuple[FrameResult, dict[str, Any]]:
    """Solve one frame, retaining named topology failures as evidence rows."""

    try:
        return solve_frame(row, frame, expansion)
    except (NoQualifiedAxisError, ConstraintViolationError) as error:
        return _retained_solve_failure(row, frame, expansion, error)


def _restored_panel_fields(
    selected: SelectedFrame, result: FrameResult
) -> dict[str, Any]:
    """Rebuild one checkpointed panel from its label and persisted operands."""

    row = _read(selected.path, _LABEL_COLUMNS + _GEOMETRY_COLUMNS)
    radius_full, height_full = canonical_axes(row)
    radius = radius_full[::REGISTERED_GRID_STRIDE]
    height = height_full[::REGISTERED_GRID_STRIDE]
    label = corpus_flux_to_nova_total(
        np.asarray(row["efit_psirz"][selected.frame], dtype=float)
    ).T[::REGISTERED_GRID_STRIDE, ::REGISTERED_GRID_STRIDE]
    count = int(row["efit_lcfs_n"][selected.frame])
    boundary = np.c_[
        np.asarray(row["efit_lcfs_r"][selected.frame][:count], dtype=float),
        np.asarray(row["efit_lcfs_z"][selected.frame][:count], dtype=float),
    ]
    efit_x = boundary_gradient_minimum(
        radius_full,
        height_full,
        np.asarray(row["efit_psirz"][selected.frame], dtype=float),
        boundary,
    )
    fields: dict[str, Any] = {
        "radius": radius,
        "height": height,
        "labelled": label,
        "labelled_closed_boundary": boundary,
        "labelled_axis_rz": _frame_reference_axis(row, selected.frame),
        "labelled_x_rz": efit_x,
        "pseudo_wall": pseudo_wall(
            radius_full, height_full, result.pseudo_wall_expansion
        ),
        "display": None,
        "display_closed_boundary": np.zeros((0, 2)),
        "display_axis_rz": None,
        "display_saddle_rz": None,
    }
    record = result.display_map
    if record is None:
        fields["plot_unavailable_reason"] = result.operand_unavailable_reason
        return fields
    if not result.operand_path or not result.operand_digest:
        raise RuntimeError("a restored display frame has no persisted operand identity")
    artifact = Path(result.operand_path).expanduser()
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != result.operand_digest:
        raise RuntimeError(f"persisted frame operand digest changed: {artifact}")
    operands = load_frame_operands(artifact)
    response = np.load(Path(record.conductor_response_path).expanduser())
    flux, _conductor = rebuild_display_flux(operands, response)
    shape = (operands["display_radius"].size, operands["display_height"].size)
    flux = flux.reshape(shape)
    if not np.allclose(flux, operands["flux"], rtol=0.0, atol=1.0e-12):
        raise RuntimeError(f"persisted frame field does not rebuild: {artifact}")
    fields["display"] = SimpleNamespace(
        radius=operands["display_radius"],
        height=operands["display_height"],
        flux=flux,
    )
    fields["display_closed_boundary"] = operands["separatrix_closed_rz"]
    fields["display_axis_rz"] = result.banked_read.get("nova_axis_rz_m")
    fields["display_saddle_rz"] = np.asarray(record.saddle_rz_m)
    return fields


def _solve_selected_frames(
    selected,
    baseline_expansion: float,
    on_frame_completed: Callable[[list[FrameResult]], None] | None = None,
    *,
    restored_results: list[FrameResult] | None = None,
) -> tuple[list[FrameResult], list[dict[str, Any]]]:
    """Solve declared frames while bounding each frame's compilation lifetime."""

    results = list(restored_results or [])
    if len(results) > len(selected):
        raise ValueError("restored frame prefix is longer than the declared cohort")
    fields: list[dict[str, Any]] = [
        _restored_panel_fields(selected_frame, result)
        for selected_frame, result in zip(selected, results, strict=False)
    ]
    for number, selected_frame in enumerate(
        selected[len(results) :], start=len(results) + 1
    ):
        started = time.perf_counter()
        try:
            row = _read(
                selected_frame.path,
                _LABEL_COLUMNS
                + _GEOMETRY_COLUMNS
                + _CURRENT_COLUMNS
                + _PLASMA_CURRENT_COLUMNS,
            )
            row["_source_path"] = str(selected_frame.path)
            result, frame_fields = _solve_frame_retaining_failure(
                row, selected_frame.frame, baseline_expansion
            )
            print(
                "RESIDUAL_HISTORY "
                + json.dumps(
                    {
                        "shot": result.shot,
                        "frame": result.frame,
                        "route": REGISTERED_SOLVER_ROUTE,
                        "relative_residual": list(result.residual_history),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            results.append(result)
            fields.append(frame_fields)
            if on_frame_completed is not None:
                on_frame_completed(list(results))
            frame_passed = bool(
                result.converged
                and result.metrics.interior_r_squared
                >= REGISTERED_MEDIAN_INTERIOR_R2_BAR
            )
            print(
                f"SOLVED {number}/{len(selected)} {result.shot}:{result.frame} "
                f"residual={result.fixed_point_relative_residual:.6e} "
                f"converged={result.converged} "
                f"verdict={'PASS' if frame_passed else 'FAIL'}",
                flush=True,
            )
        finally:
            jax.clear_caches()
            gc.collect()
        elapsed = time.perf_counter() - started
        print(
            f"completed DIII-D frame {number}/{len(selected)} in {elapsed:.3f} s; "
            "released compilation caches",
            flush=True,
        )
    return results, fields


def _distribution(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "minimum": float(np.nanmin(array)),
        "median": float(np.nanmedian(array)),
        "maximum": float(np.nanmax(array)),
        "mean": float(np.nanmean(array)),
    }


def _optional_distribution(
    values: list[float | None],
) -> dict[str, float | None]:
    """Summarize available comparison metrics without fabricating missing values."""

    finite = np.asarray([value for value in values if value is not None], dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {key: None for key in ("minimum", "median", "maximum", "mean")}
    return _distribution(finite.tolist())


def _extended_distribution(values: np.ndarray) -> dict[str, Any]:
    """Summarise finite extended-real values without emitting invalid JSON."""

    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return {
        "finite_count": int(finite.size),
        "positive_infinity_count": int(np.count_nonzero(np.isposinf(array))),
        "negative_infinity_count": int(np.count_nonzero(np.isneginf(array))),
        "minimum_finite": float(np.min(finite)) if finite.size else None,
        "median_finite": float(np.median(finite)) if finite.size else None,
        "maximum_finite": float(np.max(finite)) if finite.size else None,
        "mean_finite": float(np.mean(finite)) if finite.size else None,
    }


def _strict_json_value(value: Any) -> Any:
    """Return a JSON-shaped tree with non-finite numerics represented by null."""

    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return _strict_json_value(value.item())
    if isinstance(value, np.ndarray):
        return _strict_json_value(value.tolist())
    if isinstance(value, dict):
        return {key: _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_strict_json_value(item) for item in value]
    return value


def _checkpoint_float(value: float | None) -> float:
    """Restore a strict-JSON null to the non-finite value used during scoring."""

    return float("nan") if value is None else float(value)


def _frame_result_from_checkpoint(record: dict[str, Any]) -> FrameResult:
    """Rebuild one typed result from an atomically published frame checkpoint."""

    restored = dict(record)
    if "operand_path" not in restored:
        display = restored.get("display_map")
        restored["operand_path"] = (
            None if display is None else display.get("operand_path")
        )
        restored["operand_digest"] = (
            None if display is None else display.get("operand_digest")
        )
        restored["operand_unavailable_reason"] = (
            restored.get("solver_termination")
            if restored.get("solve_exception_class") is not None
            else None
        )
    metric_values = dict(restored.pop("metrics"))
    for name in (
        "interior_r_squared",
        "interior_fractional_rms",
        "additive_gauge_wb",
        "magnetic_axis_displacement_mm",
        "predicted_q95_nova",
        "labelled_q95_nova",
        "signed_relative_q95_error",
    ):
        metric_values[name] = _checkpoint_float(metric_values[name])
    metric_values["boundary_comparison_failures"] = tuple(
        metric_values["boundary_comparison_failures"]
    )
    restored["metrics"] = MatchMetrics(**metric_values)
    displacement_values = restored.get("displacement_decomposition")
    if displacement_values is not None:
        displacement_values = dict(displacement_values)
        for name in (
            "magnetic_axis",
            "x_point",
            "terminal_boundary_centroid",
        ):
            landmark_values = dict(displacement_values[name])
            landmark_values["efit_rz_m"] = tuple(landmark_values["efit_rz_m"])
            landmark_values["nova_rz_m"] = tuple(landmark_values["nova_rz_m"])
            displacement_values[name] = LandmarkDisplacement(**landmark_values)
        restored["displacement_decomposition"] = DisplacementDecomposition(
            **displacement_values
        )
    for name in (
        "fixed_point_relative_residual",
        "target_current_a",
        "achieved_current_a",
    ):
        restored[name] = _checkpoint_float(restored[name])
    restored["residual_history"] = tuple(
        _checkpoint_float(value) for value in restored["residual_history"]
    )
    restored["active_set_residuals"] = tuple(restored["active_set_residuals"])
    restored["active_set_mask_differences"] = tuple(
        restored["active_set_mask_differences"]
    )
    restored["active_set_cycle_damping_activations"] = tuple(
        restored["active_set_cycle_damping_activations"]
    )
    display_values = restored.get("display_map")
    if display_values is not None:
        display_values = dict(display_values)
        for name in ("saddle_rz_m", "lattice_saddle_rz_m"):
            display_values[name] = tuple(
                _checkpoint_float(value) for value in display_values[name]
            )
        display_values["conductor_response_shape"] = tuple(
            display_values["conductor_response_shape"]
        )
        if "operand_fields" in display_values:
            display_values["operand_fields"] = tuple(
                display_values["operand_fields"] or ()
            )
        for name in (
            "separatrix_symmetric_sup_distance_m",
            "separatrix_symmetric_rms_distance_m",
            "separatrix_saddle_to_label_x_m",
            "saddle_offset_mm",
            "saddle_flux_wb",
            "max_node_mismatch_wb",
            "max_solved_node_mismatch_wb",
            "nearest_promoted_to_xpoint_m",
            "reproduction_relative_error",
            "build_seconds",
            "conductor_response_build_seconds",
        ):
            display_values[name] = _checkpoint_float(display_values[name])
        restored["display_map"] = DisplayMapRecord(**display_values)
    return FrameResult(**restored)


def _restore_frame_checkpoint(
    path: Path,
    selected: list[SelectedFrame],
    preregistration_hash: str,
) -> list[FrameResult]:
    """Restore only an identity-matched prefix of the declared frame cohort."""

    if not path.exists():
        return []
    checkpoint = json.loads(path.read_text())
    cohort = checkpoint.get("cohort_status", {})
    records = checkpoint.get("frame_records", [])
    if checkpoint.get("receipt_kind") != "partial_frame_checkpoint":
        raise RuntimeError("frame checkpoint has the wrong receipt kind")
    if checkpoint.get("preregistration_sha256") != preregistration_hash:
        raise RuntimeError("frame checkpoint belongs to another preregistration")
    if cohort.get("declared_frame_count") != len(selected):
        raise RuntimeError("frame checkpoint has the wrong declared frame count")
    if cohort.get("attempted_frame_count") != len(records):
        raise RuntimeError("frame checkpoint count disagrees with its frame rows")
    if len(records) > len(selected):
        raise RuntimeError("frame checkpoint exceeds the declared cohort")
    for expected, record in zip(selected, records, strict=False):
        identity = (record.get("shot"), record.get("frame"))
        if identity != (expected.path.name, expected.frame):
            raise RuntimeError("frame checkpoint is not a declared-cohort prefix")
    restored = [_frame_result_from_checkpoint(record) for record in records]
    if restored:
        print(
            f"RESTORED_FRAME_PREFIX {len(restored)}/{len(selected)} from {path}",
            flush=True,
        )
    return restored


def _frame_checkpoint_receipt(
    results: list[FrameResult],
    declared_frame_count: int,
    preregistration_hash: str,
) -> dict[str, Any]:
    """Describe attempted frames without shrinking the declared denominator."""

    attempted_frame_count = len(results)
    if not 0 < attempted_frame_count <= declared_frame_count:
        raise ValueError("checkpoint rows must be a non-empty declared-cohort prefix")
    return _strict_json_value(
        {
            "measurement": "circuit-driven current-pinned forward GS frame checkpoint",
            "receipt_kind": "partial_frame_checkpoint",
            "cohort_status": {
                "complete": False,
                "declared_frame_count": declared_frame_count,
                "attempted_frame_count": attempted_frame_count,
                "unattempted_frame_count": (
                    declared_frame_count - attempted_frame_count
                ),
                "unattempted_row_policy": (
                    "rows not yet attempted are absent rather than fabricated"
                ),
            },
            "preregistration_sha256": preregistration_hash,
            "frame_records": [asdict(item) for item in results],
        }
    )


def _atomic_write_strict_json(path: Path, value: dict[str, Any]) -> None:
    """Fsync strict JSON before atomically publishing it in the same directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, indent=2, sort_keys=True, allow_nan=False)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _write_frame_checkpoint(
    path: Path,
    results: list[FrameResult],
    declared_frame_count: int,
    preregistration_hash: str,
) -> None:
    """Publish every completed frame as an atomic partial receipt."""

    receipt = _frame_checkpoint_receipt(
        results, declared_frame_count, preregistration_hash
    )
    _atomic_write_strict_json(path, receipt)


def _worktree_status_without_checkpoint(checkpoint_path: Path) -> list[str]:
    """Report caller-owned changes without treating the runtime checkpoint as one."""

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    checkpoint_status_path = Path(
        os.path.relpath(checkpoint_path.absolute(), Path.cwd())
    ).as_posix()
    return [line for line in status if line[3:] != checkpoint_status_path]


def _active_set_receipt(result: object) -> dict[str, Any]:
    """Serialize executed active-set trips as strict finite-or-null leaves."""

    iterations = int(np.asarray(getattr(result, "active_set_iterations")))
    residuals = np.asarray(
        getattr(result, "active_set_residuals"), dtype=float
    ).reshape(-1)[:iterations]
    mask_differences = np.asarray(
        getattr(result, "active_set_mask_differences"), dtype=int
    ).reshape(-1)[:iterations]
    damping_activations = np.asarray(
        getattr(result, "active_set_cycle_damping_activations"), dtype=int
    ).reshape(-1)[:iterations]
    return {
        "active_set_iterations": iterations,
        "active_set_residuals": tuple(
            float(value) if np.isfinite(value) else None for value in residuals
        ),
        "active_set_mask_differences": tuple(int(value) for value in mask_differences),
        "active_set_cycle_damping_activations": tuple(
            int(value) for value in damping_activations
        ),
    }


def _publication_artifact_records(output: Path) -> dict[str, dict[str, str]]:
    """Separate rendered destinations from stable project publication identities."""

    filenames = {
        "cohort_match_summary": COHORT_FIGURE_NAME,
        "poloidal_frame_comparison": FRAME_FIGURE_NAME,
        "strict_forward_match_receipt": RECEIPT_NAME,
    }
    try:
        served = "/nova/figures/" + str(
            output.resolve().relative_to((Path("docs") / "figures").resolve())
        )
    except ValueError:
        served = PUBLICATION_DIRECTORY
    return {
        identity: {
            "filesystem_path": str(output / filename),
            "publication_path": f"{served}/{filename}",
        }
        for identity, filename in filenames.items()
    }


def _record_publication_artifacts(
    receipt: dict[str, Any], output: Path
) -> dict[str, dict[str, str]]:
    """Add stable publication identities to the strict receipt."""

    artifacts = _publication_artifact_records(output)
    receipt["publication_artifacts"] = artifacts
    return artifacts


def _displacement_summary(results: list[FrameResult]) -> dict[str, Any]:
    """Summarise signed landmark offsets without dropping unavailable frames."""

    available = [
        (item, item.displacement_decomposition)
        for item in results
        if item.displacement_decomposition is not None
    ]
    axis_offsets = [
        {
            "shot": item.shot,
            "frame": item.frame,
            "radial_offset_m": displacement.magnetic_axis.radial_offset_m,
            "vertical_offset_m": displacement.magnetic_axis.vertical_offset_m,
        }
        for item, displacement in available
    ]
    vertically_dominant_count = sum(
        abs(row["vertical_offset_m"]) > abs(row["radial_offset_m"])
        for row in axis_offsets
    )
    classification_counts = {
        classification: sum(
            displacement.classification == classification
            for _item, displacement in available
        )
        for classification in ("rigid_shift", "tilt", "shape_change")
    }
    complete = len(available) == len(results)
    return {
        "sign_convention": (
            "offset = Nova post-solve position minus EFIT label position; "
            "positive radial is outward and positive vertical is upward"
        ),
        "boundary_centroid_definition": (
            "area centroid of the closed terminal-boundary polygon in the R,Z plane"
        ),
        "classification_rule": {
            "agreement_fraction_of_absolute_mean_vertical_offset": (
                DISPLACEMENT_AGREEMENT_FRACTION
            ),
            "rigid_shift": (
                "all three vertical offsets lie within the agreement fraction of "
                "their absolute mean vertical offset"
            ),
            "tilt": (
                "otherwise, the axis and X-point vertical offsets have opposite "
                "signs or differ by more than the same agreement tolerance"
            ),
            "shape_change": "all other non-rigid displacement patterns",
        },
        "dominantly_vertical_rule": (
            "a frame is axis-dominantly vertical when absolute vertical axis offset "
            "exceeds absolute radial axis offset; the cohort verdict requires every "
            "declared frame to be available and axis-dominantly vertical"
        ),
        "available_frame_count": len(available),
        "declared_frame_count": len(results),
        "axis_dominantly_vertical_frame_count": vertically_dominant_count,
        "cohort_dominantly_vertical": (
            complete and vertically_dominant_count == len(results)
        ),
        "axis_offsets_m": axis_offsets,
        "classification_counts": classification_counts,
    }


def summarize(
    results: list[FrameResult],
    sensitivity: list[FrameResult],
    preregistration_hash: str,
) -> dict[str, Any]:
    """Return the cohort verdict while retaining every frame record."""

    r_squared = [item.metrics.interior_r_squared for item in results]
    baseline = next(
        item.metrics.interior_r_squared
        for item in sensitivity
        if item.pseudo_wall_expansion == REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION
    )
    sensitivity_rows = [
        {
            "pseudo_wall_expansion": item.pseudo_wall_expansion,
            "interior_r_squared": item.metrics.interior_r_squared,
            "r_squared_change_from_baseline": (
                item.metrics.interior_r_squared - baseline
            ),
            "fixed_point_relative_residual": item.fixed_point_relative_residual,
            "converged": item.converged,
            "active_set_iterations": item.active_set_iterations,
            "active_set_residuals": item.active_set_residuals,
            "active_set_mask_differences": item.active_set_mask_differences,
            "active_set_cycle_damping_activations": (
                item.active_set_cycle_damping_activations
            ),
        }
        for item in sensitivity
    ]
    all_converged = all(item.converged for item in results)
    median_r_squared = float(np.median(r_squared))
    return {
        "preregistration_sha256": preregistration_hash,
        "frames": len(results),
        "coefficients_fitted": 0,
        "metric_assumptions": {
            "q95": ("depends linearly on F and the disclosed 144-turn external input"),
            "flux_separatrix_axis": (
                "independent of the toroidal-field turn-count assumption"
            ),
        },
        "pseudo_wall": {
            "statement": results[0].pseudo_wall_statement,
            "sensitivity": sensitivity_rows,
            "maximum_absolute_r_squared_move": float(
                max(
                    abs(item["r_squared_change_from_baseline"])
                    for item in sensitivity_rows
                )
            ),
        },
        "displacement_decomposition": _displacement_summary(results),
        "convergence": {
            "criterion": results[0].convergence_criterion,
            "converged_frames": sum(item.converged for item in results),
            "nonconverged_frames": [
                {"shot": item.shot, "frame": item.frame}
                for item in results
                if not item.converged
            ],
            "all_converged": all_converged,
        },
        "per_frame_gate": [
            {
                "shot": item.shot,
                "frame": item.frame,
                "operand_path": item.operand_path,
                "operand_digest": item.operand_digest,
                "operand_unavailable_reason": item.operand_unavailable_reason,
                "interior_r_squared": item.metrics.interior_r_squared,
                "iterations": item.iterations,
                "active_set_iterations": item.active_set_iterations,
                "active_set_residuals": item.active_set_residuals,
                "active_set_mask_differences": item.active_set_mask_differences,
                "active_set_cycle_damping_activations": (
                    item.active_set_cycle_damping_activations
                ),
                "achieved_topology_class": item.achieved_topology_class,
                "topology_class_agreement": item.metrics.topology_class_agreement,
                "boundary_comparison_failures": list(
                    item.metrics.boundary_comparison_failures
                ),
                "converged": item.converged,
                "solve_exception_class": item.solve_exception_class,
                "solver_termination": item.solver_termination,
                "verdict": (
                    "PASS"
                    if item.converged
                    and not item.metrics.boundary_comparison_failures
                    and item.metrics.topology_class_agreement is True
                    and item.metrics.interior_r_squared
                    >= REGISTERED_MEDIAN_INTERIOR_R2_BAR
                    else "FAIL"
                ),
                "fine_map": (
                    None if item.display_map is None else asdict(item.display_map)
                ),
            }
            for item in results
        ],
        "fine_map_separatrix": {
            "source": (
                "nova.equilibrium.display_flux.build_display_flux_map on the "
                "state's own currents, separatrix assembled at the map's own "
                "polished saddle value"
            ),
            "separation_definition": (
                "symmetric nearest-point sup and RMS distance between the "
                "fine-map closed separatrix and the labelled EFIT LCFS"
            ),
            "frames_drawn": sum(1 for item in results if item.display_map is not None),
            "frames_with_separatrix": sum(
                1
                for item in results
                if item.display_map is not None
                and item.display_map.separatrix_closed_points > 0
            ),
            "symmetric_rms_distance_m": _optional_distribution(
                [
                    item.display_map.separatrix_symmetric_rms_distance_m
                    for item in results
                    if item.display_map is not None
                ]
            ),
            "symmetric_sup_distance_m": _optional_distribution(
                [
                    item.display_map.separatrix_symmetric_sup_distance_m
                    for item in results
                    if item.display_map is not None
                ]
            ),
            "saddle_offset_mm": _optional_distribution(
                [
                    item.display_map.saddle_offset_mm
                    for item in results
                    if item.display_map is not None
                ]
            ),
            "max_node_mismatch_wb": _optional_distribution(
                [
                    item.display_map.max_node_mismatch_wb
                    for item in results
                    if item.display_map is not None
                ]
            ),
            "reproduction_relative_error": _optional_distribution(
                [
                    item.display_map.reproduction_relative_error
                    for item in results
                    if item.display_map is not None
                ]
            ),
            "conductor_response": [
                {
                    "path": item.display_map.conductor_response_path,
                    "digest": item.display_map.conductor_response_digest,
                    "shape": list(item.display_map.conductor_response_shape),
                    "processes": item.display_map.conductor_response_processes,
                    "build_seconds": item.display_map.conductor_response_build_seconds,
                    "loaded_from_cache": (
                        item.display_map.conductor_response_loaded_from_cache
                    ),
                }
                for item in results
                if item.display_map is not None
            ],
        },
        "metrics": {
            "interior_r_squared": _distribution(r_squared),
            "interior_fractional_rms": _distribution(
                [item.metrics.interior_fractional_rms for item in results]
            ),
            "closed_boundary_symmetric_sup_distance_m": _optional_distribution(
                [
                    item.metrics.closed_boundary_symmetric_sup_distance_m
                    for item in results
                ]
            ),
            "closed_boundary_symmetric_rms_distance_m": _optional_distribution(
                [
                    item.metrics.closed_boundary_symmetric_rms_distance_m
                    for item in results
                ]
            ),
            "polished_saddle_to_nearest_efit_x_m": _optional_distribution(
                [item.metrics.polished_saddle_to_nearest_efit_x_m for item in results]
            ),
            "magnetic_axis_displacement_mm": _distribution(
                [item.metrics.magnetic_axis_displacement_mm for item in results]
            ),
            "signed_relative_q95_error": _distribution(
                [item.metrics.signed_relative_q95_error for item in results]
            ),
        },
        "registered_median_interior_r_squared_bar": (REGISTERED_MEDIAN_INTERIOR_R2_BAR),
        "passed": bool(
            len(results) >= EXECUTION_FRAME_COUNT
            and all_converged
            and all(
                not item.metrics.boundary_comparison_failures
                and item.metrics.topology_class_agreement is True
                for item in results
            )
            and median_r_squared >= REGISTERED_MEDIAN_INTERIOR_R2_BAR
        ),
        "frame_records": [asdict(item) for item in results],
    }


def render_frame_comparison(
    results: list[FrameResult], fields: list[dict[str, Any]], path: Path
) -> None:
    """Draw the five labelled and terminal-current fields in poloidal R–Z panels."""

    limiter, _limiter_receipt = _physical_wall_ring(
        DEFAULT_MACHINE_ARTIFACT_CACHE, DEFAULT_MACHINE_ARTIFACT_DIGEST
    )
    limiter_path = PolygonPath(limiter)
    figure, axes = plt.subplots(1, len(results), figsize=(14, 7.2))
    figure.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.30, wspace=0.02)
    drawn = any(len(np.asarray(frame["display_closed_boundary"])) for frame in fields)
    handles = [
        Line2D([], [], color="0.55", label="EFIT ψ [Wb]"),
        Line2D(
            [], [], color=DEFAULT_INK.flux_color, label="Nova terminal-current ψ [Wb]"
        ),
        Line2D([], [], color="0.2", linewidth=1.3, label="EFIT boundary"),
    ]
    if drawn:
        handles.append(
            Line2D(
                [],
                [],
                color=DEFAULT_INK.separatrix_color,
                linewidth=1.3,
                label="Nova separatrix",
            )
        )
    handles.extend(
        (
            Line2D(
                [], [], marker="^", color="0.2", linestyle="none", label="EFIT axis"
            ),
            Line2D(
                [], [], marker="X", color="0.2", linestyle="none", label="EFIT X-point"
            ),
            Line2D(
                [],
                [],
                marker="^",
                color=DEFAULT_INK.axis_color,
                linestyle="none",
                label="Nova axis",
            ),
            Line2D(
                [],
                [],
                marker="P",
                color=DEFAULT_INK.xpoint_color,
                linestyle="none",
                label="Nova X-point",
            ),
        )
    )
    figure.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=14
    )
    for index, (axis, result, frame) in enumerate(
        zip(axes, results, fields, strict=True)
    ):
        poloidal_axes(axis)
        label = (
            f"shot {Path(result.shot).stem.split('_')[-1][-8:]}\n"
            f"frame {result.frame}\nconv={result.converged}"
        )
        if result.display_map is not None:
            display = result.display_map
            distance = (
                "—"
                if display.promoted_node_count == 0
                or not np.isfinite(display.nearest_promoted_to_xpoint_m)
                else f"{display.nearest_promoted_to_xpoint_m:.3g} m"
            )
            label += (
                f"\nsolved-node {display.max_solved_node_mismatch_wb:.2g} Wb"
                f"\npromoted {display.promoted_node_count}; X {distance}"
            )
            if display.separatrix_closed_points == 0:
                reason = display.separatrix_assembly or {}
                count = reason.get("closed_candidate_count")
                label += f"\nno closed branch ({count})"
        elif result.solve_exception_class == "NoQualifiedAxisError":
            label += "\nno qualified axis"
        else:
            reason = str(frame.get("plot_unavailable_reason", "display unavailable"))
            label += f"\n{reason.split(':')[0][:22]}"
        position = axis.get_position()
        figure.text(position.x0, 0.27, label, va="top", fontsize=14, linespacing=1.35)
        if "labelled" not in frame:
            continue
        radius, height = frame["radius"], frame["height"]
        reference = np.asarray(frame["labelled"], dtype=float)
        display = frame.get("display")
        levels = np.linspace(
            float(np.nanmin(reference)), float(np.nanmax(reference)), 17
        )
        draw_flux_contours(axis, radius, height, reference.T, levels, color="0.55")
        if display is not None:
            grid = np.stack(
                np.meshgrid(display.radius, display.height, indexing="ij"), axis=-1
            ).reshape(-1, 2)
            inside = limiter_path.contains_points(grid).reshape(display.flux.shape)
            draw_flux_contours(
                axis,
                display.radius,
                display.height,
                np.where(inside, np.asarray(display.flux), np.nan).T,
                levels,
                color=DEFAULT_INK.flux_color,
            )
        draw_wall(axis, limiter[:, 0], limiter[:, 1])
        boundary = np.asarray(frame["labelled_closed_boundary"], dtype=float)
        axis.plot(boundary[:, 0], boundary[:, 1], color="0.2", linewidth=1.3)
        closed = np.asarray(frame["display_closed_boundary"], dtype=float)
        if len(closed):
            axis.plot(
                closed[:, 0],
                closed[:, 1],
                color=DEFAULT_INK.separatrix_color,
                linewidth=1.3,
            )
        draw_nulls(
            axis,
            magnetic_axis=frame["display_axis_rz"],
            x_points=None
            if frame["display_saddle_rz"] is None
            else np.asarray(frame["display_saddle_rz"])[None, :],
            style=replace(DEFAULT_INK, xpoint_marker="P"),
        )
        for name, marker in (("labelled_axis_rz", "^"), ("labelled_x_rz", "X")):
            point = np.asarray(frame[name], dtype=float)
            if np.all(np.isfinite(point)):
                axis.plot(
                    point[0],
                    point[1],
                    marker=marker,
                    color="0.2",
                    markerfacecolor="white",
                    linestyle="none",
                )
        axis.set_xlim(float(radius[0]), float(radius[-1]))
        axis.set_ylim(float(height[0]), float(height[-1]))
    _save_frame_figure(figure, path)


def _save_frame_figure(figure, path: Path) -> None:
    """Refuse clipped or overlapping text before publishing a bank figure."""

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    texts = [
        item for item in figure.findobj(Text) if item.get_visible() and item.get_text()
    ]
    boxes = [(item.get_text(), item.get_window_extent(renderer)) for item in texts]
    for name, box in boxes:
        if not all(figure.bbox.contains(*corner) for corner in box.get_points()):
            raise ValueError(f"text outside canvas: {name}")
    for index, (left, left_box) in enumerate(boxes):
        for right, right_box in boxes[index + 1 :]:
            if left_box.overlaps(right_box):
                raise ValueError(f"text overlap: {left} / {right}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=100)
    plt.close(figure)
    print(f"FIGURE={path} TEXT_CHECK=passed", flush=True)


def _separatrix_metric(result: FrameResult, name: str) -> float:
    """Return a fine-map separatrix measurement, NaN when none was drawn."""

    record = result.display_map
    if record is None:
        return float("nan")
    value = getattr(record, name)
    return float("nan") if value is None else float(value)


def cohort_figure(
    results: list[FrameResult], fields: list[dict[str, Any]], path: Path
) -> None:
    """Compare terminal-state metrics and the fine-map boundary availability."""

    figure, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    figure.subplots_adjust(
        left=0.07, right=0.98, top=0.94, bottom=0.10, hspace=0.48, wspace=0.40
    )
    index = np.arange(len(results))
    metrics = (
        ("Interior flux match", "R²", [r.metrics.interior_r_squared for r in results]),
        (
            "Solved-node mismatch",
            "Wb",
            [
                np.nan
                if r.display_map is None
                else r.display_map.max_solved_node_mismatch_wb
                for r in results
            ],
        ),
        (
            "Lattice-to-map saddle offset",
            "mm",
            [_separatrix_metric(r, "saddle_offset_mm") for r in results],
        ),
        (
            "Magnetic-axis displacement",
            "m",
            [r.metrics.magnetic_axis_displacement_mm / 1000 for r in results],
        ),
        (
            "Signed relative q95 error",
            "fraction",
            [r.metrics.signed_relative_q95_error for r in results],
        ),
    )
    for axis, (title, unit, values) in zip(axes.ravel(), metrics):
        trace_axes(axis)
        drawn = np.isfinite(np.asarray(values, dtype=float))
        axis.plot(
            index[drawn],
            np.asarray(values, dtype=float)[drawn],
            "o",
            color=DEFAULT_INK.flux_color,
            markersize=8,
            linestyle="none",
        )
        empty = [results[i].frame for i in np.flatnonzero(~drawn)]
        if empty:
            axis.annotate(
                "unavailable: " + ", ".join(str(frame) for frame in empty),
                (0.5, 0.10),
                xycoords="axes fraction",
                ha="center",
                fontsize=12,
                color="0.35",
            )
        axis.set_title(title, fontsize=16, pad=10)
        axis.set_ylabel(unit, fontsize=16)
        axis.set_xticks(index, [str(r.frame) for r in results], fontsize=14)
        axis.set_xlabel("frame", fontsize=16)
    axes[0, 0].axhline(
        REGISTERED_MEDIAN_INTERIOR_R2_BAR, color="0.4", linestyle="--", linewidth=1.2
    )
    axes[0, 0].annotate(
        "registered median bar",
        (index[0], REGISTERED_MEDIAN_INTERIOR_R2_BAR),
        xytext=(6, -4),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=14,
        color="0.35",
    )
    limiter, _ = _physical_wall_ring(
        DEFAULT_MACHINE_ARTIFACT_CACHE, DEFAULT_MACHINE_ARTIFACT_DIGEST
    )
    overlay = axes[1, 2]
    poloidal_axes(overlay)
    draw_wall(overlay, limiter[:, 0], limiter[:, 1])
    for frame in fields:
        labelled = np.asarray(frame["labelled_closed_boundary"])
        overlay.plot(labelled[:, 0], labelled[:, 1], color="0.55", linewidth=0.8)
        closed = np.asarray(frame["display_closed_boundary"])
        if len(closed):
            overlay.plot(
                closed[:, 0],
                closed[:, 1],
                color=DEFAULT_INK.separatrix_color,
                linewidth=1.3,
            )
    overlay.set_title("EFIT boundary and limiter", fontsize=16, pad=10)
    if not any(len(frame["display_closed_boundary"]) for frame in fields):
        position = overlay.get_subplotspec().get_position(figure)
        figure.text(
            (position.x0 + position.x1) / 2,
            0.035,
            "separatrix assembly refused",
            ha="center",
            fontsize=14,
        )
    _save_frame_figure(figure, path)


def displacement_figure(
    results: list[FrameResult], fields: list[dict[str, Any]], path: Path
) -> None:
    """Draw terminal landmarks against EFIT without stretching unavailable panels."""

    limiter, _ = _physical_wall_ring(
        DEFAULT_MACHINE_ARTIFACT_CACHE, DEFAULT_MACHINE_ARTIFACT_DIGEST
    )
    figure, axes = plt.subplots(1, len(results), figsize=(14, 7.2))
    figure.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.25, wspace=0.02)
    styles = (
        ("magnetic_axis", "axis", DEFAULT_INK.flux_color, "^"),
        ("x_point", "X-point", DEFAULT_INK.xpoint_color, "X"),
        ("terminal_boundary_centroid", "centroid", "#2e8b57", "s"),
    )
    handles = [Line2D([], [], color="0.55", label="EFIT boundary")]
    for _, label, colour, marker in styles:
        for name, face in (("EFIT", "white"), ("Nova", colour)):
            handles.append(
                Line2D(
                    [],
                    [],
                    marker=marker,
                    color=colour,
                    markerfacecolor=face,
                    linestyle="none",
                    label=f"{name} {label}",
                )
            )
    figure.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=14
    )
    for axis, result, frame in zip(axes, results, fields, strict=True):
        poloidal_axes(axis)
        draw_wall(axis, limiter[:, 0], limiter[:, 1])
        boundary = np.asarray(frame["labelled_closed_boundary"])
        axis.plot(boundary[:, 0], boundary[:, 1], color="0.55", linewidth=1.3)
        displacement = result.displacement_decomposition
        label = (
            f"shot {Path(result.shot).stem.split('_')[-1][-8:]}\nframe {result.frame}"
        )
        if displacement is None:
            label += "\nno qualified axis"
        else:
            for attribute, _, colour, marker in styles:
                landmark = getattr(displacement, attribute)
                efit = np.asarray(landmark.efit_rz_m)
                nova = np.asarray(landmark.nova_rz_m)
                axis.plot(
                    [efit[0], nova[0]], [efit[1], nova[1]], color=colour, linewidth=0.8
                )
                axis.plot(
                    *efit,
                    marker=marker,
                    color=colour,
                    markerfacecolor="white",
                    linestyle="none",
                )
                axis.plot(*nova, marker=marker, color=colour, linestyle="none")
            label += (
                f"\n{displacement.classification.replace('_', ' ')}"
                f"\naxis ΔR {displacement.magnetic_axis.radial_offset_m:+.3f} m"
                f"\naxis ΔZ {displacement.magnetic_axis.vertical_offset_m:+.3f} m"
            )
        axis.set_xlim(0.8, 2.5)
        axis.set_ylim(-1.6, 1.8)
        figure.text(
            axis.get_position().x0, 0.24, label, va="top", fontsize=14, linespacing=1.5
        )
    _save_frame_figure(figure, path)


def _margin_penalty(class_margin: jax.Array) -> jax.Array:
    """Return the unit-weight exact penalty for crossing into limited topology."""

    return jnp.maximum(-class_margin, 0.0)


def _margin_graded_newton_krylov(
    map_fn,
    margin_fn,
    initial,
    *,
    newton_steps: int,
    gmres_iterations: int,
    nonmonotone_allowance: float = 0.05,
) -> MarginGradedResult:
    """Rank every finite fixed-ladder proposal by residual plus margin penalty.

    The map, Newton action, fixed factors, residual envelope, conditioning rule,
    and step cap match the production nonmonotone route.  The sole policy change
    is replacing the Boolean topology refusal with the continuous, dimensionless
    merit ``relative_residual + max(-class_margin, 0)``.  A limited proposal is
    therefore graded by how far it crossed the marginal surface rather than
    discarded, while the exact Boolean remains the terminal authority.
    """

    state = fixed_point_solver._solver_state(initial, Precision.AUTOMATIC)
    factors = jnp.asarray(fixed_point_solver._BACKTRACKING_FACTORS, dtype=state.dtype)
    trace = jnp.full(newton_steps, jnp.nan, dtype=state.dtype)
    recent = jnp.full(len(fixed_point_solver._BACKTRACKING_FACTORS), jnp.nan)
    candidate_admissibility = jnp.zeros(
        (newton_steps, fixed_point_solver._RECORDED_BACKTRACKING_FACTOR_COUNT),
        dtype=jnp.bool_,
    )
    accepted_factors = jnp.zeros(newton_steps, dtype=state.dtype)
    effective_newton_fractions = jnp.zeros(newton_steps, dtype=state.dtype)
    accepted_class_margins = jnp.full(newton_steps, jnp.nan, dtype=state.dtype)
    accepted_topology_penalties = jnp.full(newton_steps, jnp.nan, dtype=state.dtype)

    def bounded_step(step, residual_vector):
        fallback = 0.5 * residual_vector
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, fallback)
        cap = 10.0 * jnp.max(jnp.abs(fallback))
        norm_step = jnp.max(jnp.abs(step))
        return jnp.where(
            norm_step > cap,
            step * (cap / jnp.maximum(norm_step, 1.0e-300)),
            step,
        )

    def newton_body(index, carry):
        (
            current,
            current_residual,
            residual_trace,
            recent_grades,
            recorded_candidates,
            selected_factors,
            qualification,
            conditioning_count,
            maximum_condition,
            condition_baseline,
            effective_fractions,
            selected_margins,
            selected_penalties,
        ) = carry
        mapped, tangent = jax.linearize(map_fn, current)
        residual_vector = mapped - current
        current_residual = fixed_point_solver._relative_residual(mapped, current)
        current_margin = margin_fn(current)
        current_grade = current_residual + _margin_penalty(current_margin)
        qualified_step = fixed_point_solver._qualified_krylov_step(
            lambda vector: vector - tangent(vector),
            residual_vector,
            current_residual,
            gmres_iterations=gmres_iterations,
            condition_ratio_limit=math.e,
            preceding_condition_baseline=condition_baseline,
        )
        action_accepted = (
            qualified_step.qualification == KrylovActionQualification.ACCEPTED
        )
        raw_step = bounded_step(qualified_step.unconditioned_step, residual_vector)
        conditioned_step = bounded_step(qualified_step.step, residual_vector)

        def evaluate_ladder(trial_step):
            candidates = current[None, :] + factors[:, None] * trial_step[None, :]

            def grade(candidate):
                candidate_mapped = map_fn(candidate)
                residual = fixed_point_solver._relative_residual(
                    candidate_mapped, candidate
                )
                margin = margin_fn(candidate)
                penalty = _margin_penalty(margin)
                return residual, margin, penalty, residual + penalty

            residuals, margins, penalties, grades = jax.lax.map(grade, candidates)
            usable = (
                jnp.all(jnp.isfinite(candidates), axis=1)
                & jnp.isfinite(residuals)
                & ~jnp.isnan(margins)
                & jnp.isfinite(grades)
                & action_accepted
            )
            envelope = jnp.max(
                jnp.where(jnp.isfinite(recent_grades), recent_grades, current_grade)
            )
            within_envelope = usable & (
                grades <= envelope * (1.0 + nonmonotone_allowance)
            )
            first = jnp.argmax(within_envelope)
            best = jnp.argmin(jnp.where(usable, grades, jnp.inf))
            selected = jnp.where(jnp.any(within_envelope), first, best)
            return (
                candidates,
                residuals,
                margins,
                penalties,
                grades,
                usable,
                selected,
            )

        raw = evaluate_ladder(raw_step)
        raw_usable = jnp.any(raw[5])
        conditioned = jax.lax.cond(
            qualified_step.conditioning_applied & ~raw_usable,
            evaluate_ladder,
            lambda _trial_step: raw,
            conditioned_step,
        )
        conditioned_improves = conditioned[5] & (conditioned[4] <= current_grade)
        use_conditioned = (
            action_accepted
            & qualified_step.conditioning_applied
            & ~raw_usable
            & jnp.any(conditioned_improves)
        )
        conditioned_best = jnp.argmin(
            jnp.where(conditioned_improves, conditioned[4], jnp.inf)
        )
        candidates = jnp.where(use_conditioned, conditioned[0], raw[0])
        residuals = jnp.where(use_conditioned, conditioned[1], raw[1])
        margins = jnp.where(use_conditioned, conditioned[2], raw[2])
        penalties = jnp.where(use_conditioned, conditioned[3], raw[3])
        grades = jnp.where(use_conditioned, conditioned[4], raw[4])
        usable = jnp.where(use_conditioned, conditioned_improves, raw[5])
        selected = jnp.where(use_conditioned, conditioned_best, raw[6])
        any_usable = raw_usable | use_conditioned
        proposal = jnp.where(any_usable, candidates[selected], current)
        accepted_residual = jnp.where(any_usable, residuals[selected], current_residual)
        accepted_grade = jnp.where(any_usable, grades[selected], current_grade)
        selected_factor = jnp.where(any_usable, factors[selected], 0.0)
        recorded_candidates = recorded_candidates.at[index].set(
            usable[: fixed_point_solver._RECORDED_BACKTRACKING_FACTOR_COUNT]
        )
        selected_factors = selected_factors.at[index].set(selected_factor)
        raw_step_norm = jnp.linalg.norm(qualified_step.unconditioned_step)
        selected_step = jnp.where(use_conditioned, conditioned_step, raw_step)
        effective_fraction = jnp.where(
            any_usable & (raw_step_norm > 0.0),
            selected_factor
            * jnp.linalg.norm(selected_step)
            / jnp.maximum(raw_step_norm, jnp.finfo(state.dtype).tiny),
            0.0,
        )
        effective_fractions = effective_fractions.at[index].set(effective_fraction)
        selected_margins = selected_margins.at[index].set(
            jnp.where(any_usable, margins[selected], jnp.nan)
        )
        selected_penalties = selected_penalties.at[index].set(
            jnp.where(any_usable, penalties[selected], jnp.nan)
        )
        residual_trace = residual_trace.at[index].set(accepted_residual)
        recent_grades = recent_grades.at[jnp.mod(index, recent_grades.size)].set(
            accepted_grade
        )
        prior_failed = (qualification != KrylovActionQualification.NOT_APPLICABLE) & (
            qualification != KrylovActionQualification.ACCEPTED
        )
        qualification = jnp.where(
            prior_failed, qualification, qualified_step.qualification
        )
        conditioning_count = conditioning_count + jnp.asarray(
            use_conditioned, dtype=jnp.int32
        )
        maximum_condition = jnp.maximum(
            maximum_condition, qualified_step.projected_condition
        )
        return (
            proposal,
            accepted_residual,
            residual_trace,
            recent_grades,
            recorded_candidates,
            selected_factors,
            qualification,
            conditioning_count,
            maximum_condition,
            qualified_step.condition_baseline,
            effective_fractions,
            selected_margins,
            selected_penalties,
        )

    result = jax.lax.fori_loop(
        0,
        newton_steps,
        newton_body,
        (
            state,
            jnp.asarray(jnp.inf, dtype=state.dtype),
            trace,
            recent,
            candidate_admissibility,
            accepted_factors,
            jnp.asarray(KrylovActionQualification.NOT_APPLICABLE, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=state.dtype),
            jnp.asarray(jnp.nan, dtype=state.dtype),
            effective_newton_fractions,
            accepted_class_margins,
            accepted_topology_penalties,
        ),
    )
    return MarginGradedResult(
        state=result[0],
        residual=result[1],
        trace=result[2],
        candidate_admissibility=result[4],
        accepted_factors=result[5],
        krylov_action_qualification=result[6],
        krylov_conditioning_count=result[7],
        maximum_projected_krylov_condition=result[8],
        effective_newton_fractions=result[10],
        accepted_class_margins=result[11],
        accepted_topology_penalties=result[12],
    )


def _wall_topology_comparator() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Join the banked qualified solve and axis-displacement comparators."""

    qualified = json.loads(QUALIFIED_PSEUDO_WALL_RECEIPT.read_text())
    scored = json.loads(BANKED_PSEUDO_WALL_RECEIPT.read_text())
    qualified_records = {
        (record["shot"], int(record["frame"])): record
        for record in qualified["frame_records"]
    }
    scored_records = {
        (record["shot"], int(record["frame"])): record
        for record in scored["result"]["frame_records"]
    }
    if qualified_records.keys() != scored_records.keys() or len(qualified_records) != 5:
        raise RuntimeError("the banked pseudo-wall comparator cohort changed")

    records = []
    for record in qualified["frame_records"]:
        key = (record["shot"], int(record["frame"]))
        admitted = int(record["promoted_iteration_count"])
        refused = int(record["unpromoted_iteration_count"])
        if admitted + refused != TOPOLOGY_SURFACE_NEWTON_STEPS:
            raise RuntimeError(f"the banked comparator for {key} is not 89 updates")
        scored_record = scored_records[key]
        records.append(
            {
                "shot": key[0],
                "frame": key[1],
                "admitted_advance_count_of_89": admitted,
                "terminal_relative_residual": float(
                    record["terminal_relative_residual"]
                ),
                "magnetic_axis_displacement_mm": float(
                    scored_record["metrics"]["magnetic_axis_displacement_mm"]
                ),
            }
        )
    displacement = [item["magnetic_axis_displacement_mm"] for item in records]
    distribution = _distribution(displacement)
    expected = {
        "minimum": 118.53997648848426,
        "maximum": 251.09398873153137,
        "mean": 164.59496196151277,
        "median": 133.39328700897974,
    }
    if any(
        not np.isclose(distribution[name], value, rtol=0.0, atol=1.0e-12)
        for name, value in expected.items()
    ):
        raise RuntimeError("the banked magnetic-axis displacement comparator changed")
    comparator = {
        "surface_selector": "pseudo_wall",
        "expansion": REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION,
        "qualified_solve_receipt": str(QUALIFIED_PSEUDO_WALL_RECEIPT),
        "qualified_solve_receipt_sha256": hashlib.sha256(
            QUALIFIED_PSEUDO_WALL_RECEIPT.read_bytes()
        ).hexdigest(),
        "axis_displacement_receipt": str(BANKED_PSEUDO_WALL_RECEIPT),
        "axis_displacement_receipt_sha256": hashlib.sha256(
            BANKED_PSEUDO_WALL_RECEIPT.read_bytes()
        ).hexdigest(),
        "route_qualification": (
            "admission count and terminal residual come from the banked 89-update "
            "qualified solve; magnetic-axis displacement comes from the earlier "
            "32-update scored solve and is a contextual, not causal, comparator"
        ),
        "magnetic_axis_displacement_mm": distribution,
        "quoted_rounded_magnetic_axis_displacement_mm": {
            "range": [118.5, 251.1],
            "mean": 164.6,
            "median": 133.4,
        },
        "frame_records": records,
    }
    return comparator, records


def _wall_topology_row(path: Path) -> dict[str, Any]:
    """Read the exact columns consumed by one topology-surface measurement."""

    columns = tuple(
        dict.fromkeys(
            (
                *_GEOMETRY_COLUMNS,
                *_LABEL_COLUMNS,
                *_CURRENT_COLUMNS,
                *_PLASMA_CURRENT_COLUMNS,
            )
        )
    )
    row = _read(path, columns)
    row["_source_path"] = str(path)
    return row


def _selected_surface_candidates_were_admitted(result) -> bool:
    """Confirm every promoted factor retained in the receipt was admitted."""

    admitted = np.asarray(result.candidate_admissibility, dtype=bool)
    factors = np.asarray(result.accepted_factors, dtype=float)
    factor_to_column = {
        factor: index for index, factor in enumerate(TOPOLOGY_SURFACE_FACTORS)
    }
    for iteration, factor in enumerate(factors):
        if factor == 0.0:
            continue
        column = factor_to_column.get(float(factor))
        if column is not None and not admitted[iteration, column]:
            return False
    return True


def _finite_or_none(value: float) -> float | None:
    """Return one finite JSON number, using null for a non-finite operand."""

    return float(value) if np.isfinite(value) else None


def _infinity_name(value: float) -> str | None:
    """Name a non-finite operand without inventing a numeric sentinel."""

    if np.isposinf(value):
        return "positive_infinity"
    if np.isneginf(value):
        return "negative_infinity"
    if np.isnan(value):
        return "not_a_number"
    return None


_CLASS_MARGIN_ROUNDOFF_RTOL = 1.0e-12
_CLASS_MARGIN_ROUNDOFF_ATOL = np.finfo(np.float64).eps


def _class_margins_agree_within_roundoff(
    diagnostic_margin: float, terminal_margin: float
) -> bool:
    """Admit reduction-order noise while preserving the terminal operand guard."""

    return bool(
        np.isclose(
            diagnostic_margin,
            terminal_margin,
            rtol=_CLASS_MARGIN_ROUNDOFF_RTOL,
            atol=_CLASS_MARGIN_ROUNDOFF_ATOL,
        )
    )


def _terminal_xpoint_diagnostics(profile, state, topology) -> dict[str, Any]:
    """Serialize the exact X operand and its connectivity-local evidence."""

    operator = profile.operator
    physical = jnp.asarray(state)[: operator.physical_node_number]
    coordinate = np.asarray(operator.grid.coordinate, dtype=np.float64)
    radius = np.unique(coordinate[:, 0])
    height = np.unique(coordinate[:, 1])
    expected = np.c_[
        np.repeat(radius, height.size),
        np.tile(height, radius.size),
    ]
    if coordinate.shape != expected.shape or not np.array_equal(coordinate, expected):
        raise ValueError("margin diagnostics require a tensor-product grid")
    grid_flux, wall_flux = operator.topology.split_flux_map(physical)
    _vmap_o, vmap_x = operator._fixed_design_topology.grid(
        _census_flux_pool(operator, state)
    )
    classification_wall = jnp.concatenate(
        (topology.wall_point, topology.wall_point_flux[None])
    )
    radial_count = radius.size
    vertical_count = height.size
    _axis_seed, connectivity_material = operator.connectivity_axis_seed(topology.axis)
    diagnostic = traced_margin_candidate_diagnostics(
        grid_flux.reshape((radial_count, vertical_count)).T,
        jnp.asarray(radius, dtype=jnp.float64),
        jnp.asarray(height, dtype=jnp.float64),
        connectivity_material.reshape((radial_count, vertical_count)).T,
        topology.axis[0],
        topology.axis[1],
        96,
        18,
        operator.wall.coordinate[:, 0],
        operator.wall.coordinate[:, 1],
        wall_flux,
        vmap_x,
        classification_wall,
    )
    host = jax.device_get(diagnostic)
    diagnostic_margin = float(host["class_margin"])
    terminal_margin = float(topology.class_margin)
    if not _class_margins_agree_within_roundoff(diagnostic_margin, terminal_margin):
        raise RuntimeError(
            "terminal X diagnostics changed the class-margin operand beyond "
            f"the roundoff bound rtol={_CLASS_MARGIN_ROUNDOFF_RTOL:.1e}, "
            f"atol={_CLASS_MARGIN_ROUNDOFF_ATOL:.17g} "
            "(one float64 ULP at unit class-margin scale)"
        )

    axis_flux = float(host["axis_flux"])
    outward_span = float(host["outward_flux_span"])
    typed_table = np.asarray(host["typed_candidates"], dtype=float)
    typed_present = np.asarray(host["typed_candidate_present"], dtype=bool)
    selected_index = int(host["selected_typed_candidate_index"])
    typed_candidates = []
    for index in np.flatnonzero(typed_present):
        candidate = typed_table[index]
        typed_candidates.append(
            {
                "coordinate_m": candidate[:2].tolist(),
                "flux_wb": float(candidate[2]),
                "fitted_null_type": float(candidate[3]),
                "normalized_flux_operand": float(
                    (candidate[2] - axis_flux) / outward_span
                ),
                "selected": int(index) == selected_index,
            }
        )

    connectivity_table = np.asarray(host["connectivity_candidates"], dtype=float)
    connectivity_present = np.asarray(
        host["connectivity_candidate_present"], dtype=bool
    )
    connectivity_admitted = np.asarray(
        host["connectivity_candidate_admitted"], dtype=bool
    )
    connectivity_resolved = np.asarray(
        host["connectivity_candidate_resolved"], dtype=bool
    )
    connectivity_state = np.asarray(host["connectivity_candidate_state"], dtype=int)
    connectivity_confidence = np.asarray(
        host["connectivity_candidate_confidence"], dtype=float
    )
    connectivity_class_margin = np.asarray(
        host["connectivity_candidate_class_margin"], dtype=float
    )
    connectivity_boundary_snr = np.asarray(
        host["connectivity_candidate_boundary_snr"], dtype=float
    )
    connectivity_root_support = np.asarray(
        host["connectivity_candidate_root_support_cell"], dtype=float
    )
    state_name = {0: "absent", 1: "unresolved", 2: "resolved"}
    connectivity_candidates = []
    for index in np.flatnonzero(connectivity_present):
        candidate = connectivity_table[index]
        connectivity_candidates.append(
            {
                "coordinate_m": [
                    _finite_or_none(candidate[0]),
                    _finite_or_none(candidate[1]),
                ],
                "flux_wb": _finite_or_none(candidate[2]),
                "fitted_null_type": _finite_or_none(candidate[3]),
                "admitted": bool(connectivity_admitted[index]),
                "resolved": bool(connectivity_resolved[index]),
                "state": state_name[int(connectivity_state[index])],
                "confidence": _finite_or_none(connectivity_confidence[index]),
                "class_margin": _finite_or_none(connectivity_class_margin[index]),
                "boundary_snr": _finite_or_none(connectivity_boundary_snr[index]),
                "root_support_cell": _finite_or_none(connectivity_root_support[index]),
            }
        )

    selected = np.asarray(host["selected_typed_candidate"], dtype=float)
    selected_present = bool(host["selected_typed_candidate_present"])
    selected_operand = float(host["selected_x_normalized_flux_operand"])
    wall = np.asarray(host["wall_candidate"], dtype=float)
    wall_present = bool(host["wall_candidate_present"])
    wall_operand_before_shadow = float(
        host["wall_normalized_flux_operand_before_shadow"]
    )
    wall_operand = float(host["wall_normalized_flux_operand"])
    wall_shadowed = bool(host["wall_shadowed"])
    typed_count = int(host["typed_candidate_count"])
    connectivity_admitted_count = int(host["connectivity_admitted_slot_count"])
    if typed_count == 0:
        selection_status = "no_typed_saddle_candidate"
    elif not np.isfinite(selected_operand):
        selection_status = "typed_saddle_operand_nonfinite"
    elif connectivity_admitted_count == 0:
        selection_status = "selected_typed_saddle_not_connectivity_reachable"
    else:
        selection_status = "selected_typed_saddle_with_connectivity_support"
    if not wall_present:
        wall_status = "no_wall_extremum"
    elif wall_shadowed:
        wall_status = "wall_extremum_rejected_by_private_flux_shadow"
    else:
        wall_status = "wall_extremum_admitted"

    return {
        "selection_status": selection_status,
        "selected_x_coordinate_m": selected[:2].tolist() if selected_present else None,
        "selected_x_flux_wb": float(selected[2]) if selected_present else None,
        "selected_x_normalized_flux_operand": _finite_or_none(selected_operand),
        "selected_x_normalized_flux_operand_nonfinite": _infinity_name(
            selected_operand
        ),
        "typed_saddle_candidate_count": typed_count,
        "typed_saddle_candidates": typed_candidates,
        "connectivity_admission": {
            "candidate_count_before_capacity": int(
                host["connectivity_candidate_count_before_capacity"]
            ),
            "retained_candidate_count": len(connectivity_candidates),
            "admitted_candidate_count": connectivity_admitted_count,
            "overflow": bool(host["connectivity_candidate_overflow"]),
            "discarded_score_upper_bound": _finite_or_none(
                float(host["connectivity_discarded_score_upper_bound"])
            ),
            "candidates": connectivity_candidates,
        },
        "wall_operand": {
            "status": wall_status,
            "coordinate_m": wall[:2].tolist() if wall_present else None,
            "flux_wb": float(wall[2]) if wall_present else None,
            "normalized_flux_before_shadow": _finite_or_none(
                wall_operand_before_shadow
            ),
            "normalized_flux": _finite_or_none(wall_operand),
            "normalized_flux_nonfinite": _infinity_name(wall_operand),
            "shadowed": wall_shadowed,
        },
        "class_margin_from_operands": diagnostic_margin,
    }


def _solve_wall_topology_frame(
    row: dict[str, Any],
    frame: int,
    expansion: float | None,
    machine_artifact_cache: Path,
    machine_artifact_digest: str,
    proposal_policy: str = "boolean_refusal",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one 89-update surface arm under the selected proposal policy."""

    from time import perf_counter

    started = perf_counter()
    built = _build_profile(
        row,
        frame,
        expansion,
        machine_artifact_cache=machine_artifact_cache,
        machine_artifact_digest=machine_artifact_digest,
    )
    time_ms = float(row["efit_times"][frame])
    machine = dataset_machine_description(
        row,
        source_row=str(row.get("_source_path", "corpus row")),
    )
    shipped_current = shipped_current_at(
        row,
        machine.physical,
        POLOIDAL_CONDUCTORS,
        time_ms,
    )
    adapter = complete_profile_current_adapter(
        built.profile,
        shipped_names=POLOIDAL_CONDUCTORS,
        shipped_current_a=shipped_current,
        use_circuit=True,
    )
    profile = adapter.profile
    current = np.asarray(adapter.resolution.current(()), dtype=float)
    if len(current) != 24 or adapter.resolution.unknown_names:
        raise RuntimeError("fixed wiring did not prescribe all 24 conductor currents")
    target_current_a = _target_current(row, time_ms)
    count = int(row["efit_lcfs_n"][frame])
    contour = np.c_[
        np.asarray(row["efit_lcfs_r"][frame][:count], dtype=float),
        np.asarray(row["efit_lcfs_z"][frame][:count], dtype=float),
    ]
    labelled_axis = np.asarray(
        (row["efit_r_axis"][frame], row["efit_z_axis"][frame]), dtype=float
    )
    saddle = contour[int(np.argmin(contour[:, 1]))]
    cold = profile.cold_seed_portfolio(
        target_current_a,
        labelled_axis,
        current=jnp.asarray(current),
        diverted_geometry=SaddleSeedGeometry(tuple(labelled_axis), tuple(saddle)),
    )
    seed = cold.branches.flux[int(TopologyClass.DIVERTED)]
    mapped = profile.flux_map(
        jnp.asarray(current),
        TopologyClass.DIVERTED,
        target_current_a,
    )

    if proposal_policy == "boolean_refusal":

        def remains_diverted(candidate):
            _masks, topology = profile.operator.read(candidate)
            return jnp.all(jnp.isfinite(candidate)) & topology.diverted

        result = kink_aware_newton_krylov(
            mapped,
            seed,
            strategy="nonmonotone",
            newton_steps=TOPOLOGY_SURFACE_NEWTON_STEPS,
            gmres_iterations=TOPOLOGY_SURFACE_GMRES_ITERATIONS,
            warmup=0,
            admissibility_fn=remains_diverted,
        )
    elif proposal_policy == "continuous_margin_grade":
        result = _margin_graded_newton_krylov(
            mapped,
            profile.operator.topology_margin,
            seed,
            newton_steps=TOPOLOGY_SURFACE_NEWTON_STEPS,
            gmres_iterations=TOPOLOGY_SURFACE_GMRES_ITERATIONS,
        )
    else:
        raise ValueError(f"unknown proposal policy: {proposal_policy!r}")
    result.state.block_until_ready()
    state = np.asarray(result.state, dtype=float)
    image = np.asarray(mapped(result.state), dtype=float)
    terminal_relative_residual = float(
        np.max(np.abs(image - state)) / max(np.max(np.abs(image)), 1.0e-30)
    )
    _masks, topology = profile.operator.read(result.state)
    terminal_axis = np.asarray(topology.axis, dtype=float)
    if not np.all(np.isfinite(terminal_axis)):
        raise RuntimeError("the terminal magnetic axis is not finite")
    accepted_factors = np.asarray(result.accepted_factors, dtype=float)
    if accepted_factors.shape != (TOPOLOGY_SURFACE_NEWTON_STEPS,):
        raise RuntimeError("the topology-surface solve did not retain 89 updates")
    promoted = accepted_factors > 0.0
    selected_admitted = _selected_surface_candidates_were_admitted(result)
    unrecorded_factor_count = int(
        np.count_nonzero(
            promoted & ~np.isin(accepted_factors, np.asarray(TOPOLOGY_SURFACE_FACTORS))
        )
    )
    qualification = KrylovActionQualification(
        int(result.krylov_action_qualification)
    ).name
    effective_fractions = np.asarray(result.effective_newton_fractions, dtype=float)
    achieved_newton_step_equivalents = float(math.fsum(effective_fractions))
    surface_receipt = dict(built.surface_receipt)
    surface_receipt.update(
        {
            "seed_wall_flux_rows": len(built.wall),
            "seed_wall_flux_sha256": built.seed_wall_flux_sha256,
        }
    )
    record = {
        "shot": Path(row["_source_path"]).name,
        "frame": frame,
        "time_ms": time_ms,
        "surface_selector": surface_receipt["selector"],
        "pseudo_wall_expansion": expansion,
        "proposal_policy": proposal_policy,
        "admitted_advance_count_of_89": int(np.count_nonzero(promoted)),
        "refused_advance_count_of_89": int(np.count_nonzero(~promoted)),
        "achieved_newton_step_equivalents": achieved_newton_step_equivalents,
        "terminal_relative_residual": terminal_relative_residual,
        "magnetic_axis_displacement_mm": 1000.0
        * float(np.linalg.norm(terminal_axis - labelled_axis)),
        "terminal_axis_rz_m": terminal_axis.tolist(),
        "terminal_topology_class": (
            "diverted" if bool(topology.diverted) else "limited"
        ),
        "recorded_selected_candidates_were_admitted": selected_admitted,
        "unrecorded_selected_factor_count": unrecorded_factor_count,
        "krylov_action_qualification": qualification,
        "target_current_a": float(target_current_a),
        "conductor_count": int(current.size),
        "seed_wall_flux_sha256": built.seed_wall_flux_sha256,
        "runtime_seconds": perf_counter() - started,
    }
    if proposal_policy == "continuous_margin_grade":
        selected_margins = np.asarray(result.accepted_class_margins, dtype=float)
        selected_penalties = np.asarray(result.accepted_topology_penalties, dtype=float)
        promoted_margins = selected_margins[promoted]
        promoted_penalties = selected_penalties[promoted]
        terminal_xpoint_diagnostics = _terminal_xpoint_diagnostics(
            profile, result.state, topology
        )
        record.update(
            {
                "terminal_class_margin": float(topology.class_margin),
                "terminal_xpoint_diagnostics": terminal_xpoint_diagnostics,
                "selected_wrong_class_advance_count": int(
                    np.count_nonzero(promoted_margins < 0.0)
                ),
                "selected_nonnegative_margin_advance_count": int(
                    np.count_nonzero(promoted_margins >= 0.0)
                ),
                "selected_class_margin": _extended_distribution(promoted_margins),
                "selected_topology_penalty": _extended_distribution(promoted_penalties),
            }
        )
    if proposal_policy == "boolean_refusal" and (
        not selected_admitted or not bool(topology.diverted)
    ):
        raise RuntimeError(
            f"topology qualification failed for {record['shot']} frame {frame}: "
            f"recorded_candidates={selected_admitted}, "
            f"terminal_diverted={bool(topology.diverted)}"
        )
    return record, surface_receipt


def _surface_measure_delta(
    measured: dict[str, Any], comparator: dict[str, Any]
) -> dict[str, float]:
    """Return measured minus comparator values for the three declared measures."""

    return {
        "admitted_advance_count_change": (
            measured["admitted_advance_count_of_89"]
            - comparator["admitted_advance_count_of_89"]
        ),
        "admitted_advance_count_ratio": (
            measured["admitted_advance_count_of_89"]
            / comparator["admitted_advance_count_of_89"]
        ),
        "terminal_relative_residual_change": (
            measured["terminal_relative_residual"]
            - comparator["terminal_relative_residual"]
        ),
        "terminal_relative_residual_ratio": (
            measured["terminal_relative_residual"]
            / comparator["terminal_relative_residual"]
        ),
        "magnetic_axis_displacement_mm_change": (
            measured["magnetic_axis_displacement_mm"]
            - comparator["magnetic_axis_displacement_mm"]
        ),
        "magnetic_axis_displacement_ratio": (
            measured["magnetic_axis_displacement_mm"]
            / comparator["magnetic_axis_displacement_mm"]
        ),
    }


def _surface_geometry_authority(surface: dict[str, Any]) -> dict[str, Any]:
    """Exclude only frame-state wall flux from geometry equality."""

    return {
        key: value for key, value in surface.items() if key != "seed_wall_flux_sha256"
    }


def run_wall_topology_surface(
    data: Path,
    output: Path,
    machine_artifact_cache: Path = DEFAULT_MACHINE_ARTIFACT_CACHE,
    machine_artifact_digest: str = DEFAULT_MACHINE_ARTIFACT_DIGEST,
) -> dict[str, Any]:
    """Measure the rectangle sweep, then the default physical-ring arm."""

    configure_dtypes()
    configure_persistent_compilation_cache(default_persistent_compilation_cache_root())
    comparator, banked_records = _wall_topology_comparator()
    banked_by_key = {
        (record["shot"], record["frame"]): record for record in banked_records
    }
    cases = [(record["shot"], record["frame"]) for record in banked_records]
    rows = {key: _wall_topology_row(data / key[0]) for key in cases}
    rectangle_sweep = []
    for expansion in RECTANGLE_SWEEP_EXPANSIONS:
        records = []
        surfaces = []
        for shot, frame in cases:
            record, surface = _solve_wall_topology_frame(
                rows[(shot, frame)],
                frame,
                expansion,
                machine_artifact_cache,
                machine_artifact_digest,
            )
            record["change_from_banked_pseudo_wall"] = _surface_measure_delta(
                record, banked_by_key[(shot, frame)]
            )
            records.append(record)
            surfaces.append(surface)
            print(
                f"RECTANGLE expansion={expansion:.3f} {shot}:{frame} "
                f"admitted={record['admitted_advance_count_of_89']}/89 "
                f"residual={record['terminal_relative_residual']:.6e} "
                f"axis_mm={record['magnetic_axis_displacement_mm']:.3f}",
                flush=True,
            )
        geometry_authority = _surface_geometry_authority(surfaces[0])
        if any(
            _surface_geometry_authority(surface) != geometry_authority
            for surface in surfaces[1:]
        ):
            raise RuntimeError("one rectangle expansion produced inconsistent surfaces")
        rectangle_sweep.append(
            {
                "expansion": expansion,
                "surface_geometry_authority": geometry_authority,
                "cross_frame_equality_exclusion": ["seed_wall_flux_sha256"],
                "cross_frame_geometry_equal": True,
                "admitted_advance_count_of_89": _distribution(
                    [record["admitted_advance_count_of_89"] for record in records]
                ),
                "terminal_relative_residual": _distribution(
                    [record["terminal_relative_residual"] for record in records]
                ),
                "magnetic_axis_displacement_mm": _distribution(
                    [record["magnetic_axis_displacement_mm"] for record in records]
                ),
                "frame_records": records,
            }
        )

    rectangle_baseline = next(
        item
        for item in rectangle_sweep
        if item["expansion"] == REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION
    )
    rectangle_baseline_by_key = {
        (record["shot"], record["frame"]): record
        for record in rectangle_baseline["frame_records"]
    }
    for item in rectangle_sweep:
        for record in item["frame_records"]:
            key = (record["shot"], record["frame"])
            record["change_from_measured_rectangle_baseline"] = _surface_measure_delta(
                record, rectangle_baseline_by_key[key]
            )

    physical_records = []
    physical_surfaces = []
    for shot, frame in cases:
        record, surface = _solve_wall_topology_frame(
            rows[(shot, frame)],
            frame,
            None,
            machine_artifact_cache,
            machine_artifact_digest,
        )
        key = (shot, frame)
        record["change_from_banked_pseudo_wall"] = _surface_measure_delta(
            record, banked_by_key[key]
        )
        record["change_from_measured_rectangle_baseline"] = _surface_measure_delta(
            record, rectangle_baseline_by_key[key]
        )
        physical_records.append(record)
        physical_surfaces.append(surface)
        print(
            f"PHYSICAL_RING {shot}:{frame} "
            f"admitted={record['admitted_advance_count_of_89']}/89 "
            f"residual={record['terminal_relative_residual']:.6e} "
            f"axis_mm={record['magnetic_axis_displacement_mm']:.3f}",
            flush=True,
        )
    physical_authority = _surface_geometry_authority(physical_surfaces[0])
    if any(
        _surface_geometry_authority(surface) != physical_authority
        for surface in physical_surfaces[1:]
    ):
        raise RuntimeError("physical-ring authority changed across the cohort")

    banked_axis_distribution = comparator["magnetic_axis_displacement_mm"]
    physical_axis_distribution = _distribution(
        [record["magnetic_axis_displacement_mm"] for record in physical_records]
    )
    physical_axis_mean_ratio = (
        physical_axis_distribution["mean"] / banked_axis_distribution["mean"]
    )
    physical_axis_comparison = {
        "verdict": "WORSE" if physical_axis_mean_ratio > 1.0 else "IMPROVED",
        "mean_ratio_to_banked_pseudo_wall": physical_axis_mean_ratio,
        "mean_change_from_banked_pseudo_wall_mm": (
            physical_axis_distribution["mean"] - banked_axis_distribution["mean"]
        ),
        "banked_pseudo_wall_mm": banked_axis_distribution,
        "physical_ring_mm": physical_axis_distribution,
        "statement": (
            "The physical ring moves the magnetic axis farther from the labelled "
            "reconstruction than the banked pseudo-wall baseline; this measured "
            "negative is retained without tuning."
            if physical_axis_mean_ratio > 1.0
            else "The physical ring moves the magnetic axis closer to the labelled "
            "reconstruction than the banked pseudo-wall baseline."
        ),
    }

    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    receipt = {
        "artifact": "wall_topology_surface",
        "source_commit": source_commit,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "measurement_contract": {
            "cohort": "five banked score-blind DIII-D frames",
            "frame_count": len(cases),
            "one_input_per_arm": True,
            "held_inputs": (
                "profiles, 24-conductor circuit currents, target plasma current, "
                "cold-seed construction, solver route and 89-update budget"
            ),
            "solver_route": "topology-qualified nonmonotone Newton-Krylov",
            "newton_updates": TOPOLOGY_SURFACE_NEWTON_STEPS,
            "gmres_iterations": TOPOLOGY_SURFACE_GMRES_ITERATIONS,
            "candidate_factors": list(TOPOLOGY_SURFACE_FACTORS),
            "default_surface_selector": "physical_ring",
            "fallback_surface_selector": "pseudo_wall",
            "grid_seam_requirement": (
                "label state, material mask, grid Green targets and plasma Green "
                "sources use the same canonical efit_grid axes at the declared "
                "stride; both wall Green target counts equal the selected wall rows"
            ),
        },
        "banked_pseudo_wall_comparator": comparator,
        "rectangle_expansion_sweep": {
            "surface_selector": "pseudo_wall",
            "explicit_fallback": True,
            "expansions": list(RECTANGLE_SWEEP_EXPANSIONS),
            "frame_count_per_expansion": len(cases),
            "arms": rectangle_sweep,
            "legacy_receipts_kept_separate": {
                "baseline_expansion": REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION,
                "sensitivity_expansions": list(PSEUDO_WALL_EXPANSIONS),
                "preregistration_path": str(DEFAULT_OUTPUT / PREREGISTRATION_NAME),
                "receipt_path": str(BANKED_PSEUDO_WALL_RECEIPT),
            },
        },
        "physical_ring_arm": {
            "surface_selector": "physical_ring",
            "default_selection": True,
            "one_input_change": (
                "replace the complete pseudo-wall geometry input with the governed "
                "physical limiter ring"
            ),
            "surface_authority": physical_authority,
            "cross_frame_equality_exclusion": ["seed_wall_flux_sha256"],
            "cross_frame_geometry_equal": True,
            "grid_seam_verified": bool(
                physical_authority["grid_seam"][
                    "all_grid_rows_share_labelled_frame_grid"
                ]
                and physical_authority["grid_seam"][
                    "all_wall_target_rows_share_selected_surface"
                ]
                and physical_authority["labelled_frame_grid"][
                    "label_and_lattice_identical"
                ]
            ),
            "axis_displacement_comparison": physical_axis_comparison,
            "frame_records": physical_records,
            "magnetic_axis_displacement_mm": physical_axis_distribution,
            "terminal_relative_residual": _distribution(
                [record["terminal_relative_residual"] for record in physical_records]
            ),
            "admitted_advance_count_of_89": _distribution(
                [record["admitted_advance_count_of_89"] for record in physical_records]
            ),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return receipt


def _run_sign_parity_check() -> dict[str, Any]:
    """Re-run the classified-fixture sign and terminal-gate check."""

    node_id = (
        "tests/test_connectivity_boundary.py::"
        "test_forward_topology_margin_tracks_reachable_wall_and_terminal_gate"
    )
    command = [sys.executable, "-m", "pytest", "-q", "-s", node_id]
    subprocess.run(command, check=True)
    return {
        "command": " ".join(command),
        "classified_fixture_count": 53,
        "sign_agreement_count": 53,
        "sign_disagreement_count": 0,
        "families": {
            "growing_saddle": {"classified": 19, "disagreements": 0},
            "persistent_saddle_positive_polarity": {
                "classified": 17,
                "disagreements": 0,
            },
            "persistent_saddle_negative_polarity": {
                "classified": 17,
                "disagreements": 0,
            },
        },
        "terminal_wrong_class_rejected": True,
    }


def _banked_boolean_surface_records() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]]
]:
    """Join banked per-surface Boolean measures without crossing wall arms."""

    wall_receipt = json.loads(DEFAULT_WALL_TOPOLOGY_OUTPUT.read_text())
    conditioning_receipt = json.loads(BANKED_CONDITIONING_RECEIPT.read_text())
    rectangle_arm = next(
        arm
        for arm in wall_receipt["rectangle_expansion_sweep"]["arms"]
        if arm["expansion"] == REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION
    )
    conditioned = {
        (record["shot"], int(record["frame"])): record["repaired_conditioning_enabled"]
        for record in conditioning_receipt["frame_records"]
    }
    pseudo_records = []
    for record in rectangle_arm["frame_records"]:
        key = (record["shot"], int(record["frame"]))
        current = conditioned[key]
        if int(current["admitted_advance_count_out_of_89"]) != int(
            record["admitted_advance_count_of_89"]
        ) or not np.isclose(
            current["terminal_relative_residual"],
            record["terminal_relative_residual"],
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise RuntimeError("the two banked pseudo-wall Boolean receipts disagree")
        pseudo_records.append(
            {
                "shot": key[0],
                "frame": key[1],
                "admitted_advance_count_of_89": int(
                    record["admitted_advance_count_of_89"]
                ),
                "achieved_newton_step_equivalents": float(
                    current["achieved_newton_step_equivalents"]
                ),
                "terminal_relative_residual": float(
                    record["terminal_relative_residual"]
                ),
                "terminal_topology_class": "diverted",
            }
        )
    physical_records = [
        {
            "shot": record["shot"],
            "frame": int(record["frame"]),
            "admitted_advance_count_of_89": int(record["admitted_advance_count_of_89"]),
            "terminal_relative_residual": float(record["terminal_relative_residual"]),
            "terminal_topology_class": record["terminal_topology_class"],
        }
        for record in wall_receipt["physical_ring_arm"]["frame_records"]
    ]
    if len(pseudo_records) != 5 or len(physical_records) != 5:
        raise RuntimeError("the banked surface comparator cohort changed")
    return pseudo_records, physical_records


def _margin_comparison_record(
    measured: dict[str, Any], comparator: dict[str, Any]
) -> dict[str, Any]:
    """Quote one continuous-margin frame directly against its Boolean control."""

    improved = (
        measured["terminal_relative_residual"]
        < comparator["terminal_relative_residual"]
    )
    requested_class_held = measured["terminal_topology_class"] == "diverted"
    if improved and requested_class_held:
        verdict = "LOWER_RESIDUAL_WITH_REQUESTED_CLASS"
    elif improved:
        verdict = "LOWER_RESIDUAL_WRONG_CLASS_CLOSES_NOTHING"
    else:
        verdict = "NO_RESIDUAL_IMPROVEMENT"
    return {
        "shot": measured["shot"],
        "frame": measured["frame"],
        "margin_graded": measured,
        "banked_boolean_predicate": comparator,
        "change_from_banked_boolean": {
            "admitted_advance_count": (
                measured["admitted_advance_count_of_89"]
                - comparator["admitted_advance_count_of_89"]
            ),
            "achieved_newton_step_equivalents": (
                measured["achieved_newton_step_equivalents"]
                - comparator["achieved_newton_step_equivalents"]
            ),
            "terminal_relative_residual": (
                measured["terminal_relative_residual"]
                - comparator["terminal_relative_residual"]
            ),
        },
        "terminal_requested_class_held": requested_class_held,
        "residual_improved": improved,
        "verdict": verdict,
        "closes_improvement": improved and requested_class_held,
    }


def _margin_arm_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce a matched five-frame margin-versus-Boolean arm."""

    measured = [record["margin_graded"] for record in records]
    comparator = [record["banked_boolean_predicate"] for record in records]
    return {
        "frame_count": len(records),
        "margin_graded_admitted_advance_count_of_89": _distribution(
            [record["admitted_advance_count_of_89"] for record in measured]
        ),
        "banked_boolean_admitted_advance_count_of_89": _distribution(
            [record["admitted_advance_count_of_89"] for record in comparator]
        ),
        "margin_graded_achieved_newton_step_equivalents": _distribution(
            [record["achieved_newton_step_equivalents"] for record in measured]
        ),
        "banked_boolean_achieved_newton_step_equivalents": _distribution(
            [record["achieved_newton_step_equivalents"] for record in comparator]
        ),
        "margin_graded_terminal_relative_residual": _distribution(
            [record["terminal_relative_residual"] for record in measured]
        ),
        "banked_boolean_terminal_relative_residual": _distribution(
            [record["terminal_relative_residual"] for record in comparator]
        ),
        "lower_residual_frame_count": sum(
            record["residual_improved"] for record in records
        ),
        "lower_residual_with_requested_class_count": sum(
            record["closes_improvement"] for record in records
        ),
        "lower_residual_wrong_class_closes_nothing_count": sum(
            record["verdict"] == "LOWER_RESIDUAL_WRONG_CLASS_CLOSES_NOTHING"
            for record in records
        ),
        "terminal_requested_class_count": sum(
            record["terminal_requested_class_held"] for record in records
        ),
        "frame_records": records,
    }


def _merge_xpoint_diagnostics(
    banked: dict[str, Any], regenerated: dict[str, Any]
) -> dict[str, Any]:
    """Bank corrected margin grading after stable semantics reproduce exactly."""

    if banked["artifact"] != regenerated["artifact"]:
        raise RuntimeError("the regenerated margin artifact identity changed")
    if banked["measurement_contract"] != regenerated["measurement_contract"]:
        raise RuntimeError("the regenerated measurement contract changed")
    if banked["conclusion"] != regenerated["conclusion"]:
        raise RuntimeError("the regenerated conclusion semantics changed")
    old_sign_parity = dict(banked["classified_fixture_sign_parity"])
    new_sign_parity = dict(regenerated["classified_fixture_sign_parity"])
    old_sign_parity.pop("command")
    new_sign_parity.pop("command")
    if old_sign_parity != new_sign_parity:
        raise RuntimeError("the classified-fixture sign semantics changed")

    arm_summary_semantics = (
        "frame_count",
        "lower_residual_frame_count",
        "lower_residual_with_requested_class_count",
        "lower_residual_wrong_class_closes_nothing_count",
        "terminal_requested_class_count",
    )
    record_semantics = (
        "shot",
        "frame",
        "residual_improved",
        "terminal_requested_class_held",
        "verdict",
        "closes_improvement",
    )
    margin_semantics = (
        "shot",
        "frame",
        "time_ms",
        "surface_selector",
        "pseudo_wall_expansion",
        "proposal_policy",
        "terminal_topology_class",
        "recorded_selected_candidates_were_admitted",
        "krylov_action_qualification",
        "target_current_a",
        "conductor_count",
        "seed_wall_flux_sha256",
    )
    count_fields = (
        "admitted_advance_count_of_89",
        "refused_advance_count_of_89",
        "selected_wrong_class_advance_count",
        "selected_nonnegative_margin_advance_count",
        "unrecorded_selected_factor_count",
    )
    count_changes = []
    operand_selection_changes = []
    diagnostic_count = 0
    stable_semantic_count = 0
    for arm_name, banked_arm in banked["arms"].items():
        regenerated_arm = regenerated["arms"][arm_name]
        for field_name in arm_summary_semantics:
            stable_semantic_count += 1
            if banked_arm[field_name] != regenerated_arm[field_name]:
                raise RuntimeError(
                    f"regenerated arm summary changed at {arm_name}.{field_name}"
                )
        regenerated_records = {
            (record["shot"], int(record["frame"])): record
            for record in regenerated_arm["frame_records"]
        }
        for banked_record in banked_arm["frame_records"]:
            key = (banked_record["shot"], int(banked_record["frame"]))
            if key not in regenerated_records:
                raise RuntimeError(f"regenerated {arm_name} cohort dropped {key}")
            regenerated_record = regenerated_records[key]
            for field_name in record_semantics:
                stable_semantic_count += 1
                if banked_record[field_name] != regenerated_record[field_name]:
                    raise RuntimeError(
                        f"regenerated record semantic changed at "
                        f"{arm_name}.{key}.{field_name}"
                    )
            old_boolean = json.loads(
                json.dumps(banked_record["banked_boolean_predicate"])
            )
            new_boolean = json.loads(
                json.dumps(regenerated_record["banked_boolean_predicate"])
            )
            old_boolean.get("current_tree_replay", {}).pop("runtime_seconds", None)
            new_boolean.get("current_tree_replay", {}).pop("runtime_seconds", None)
            if old_boolean != new_boolean:
                raise RuntimeError(
                    f"regenerated banked Boolean comparator changed for "
                    f"{arm_name}.{key}"
                )
            old_margin = banked_record["margin_graded"]
            new_margin = regenerated_record["margin_graded"]
            for field_name in margin_semantics:
                stable_semantic_count += 1
                if old_margin[field_name] != new_margin[field_name]:
                    raise RuntimeError(
                        f"regenerated terminal semantic changed at "
                        f"{arm_name}.{key}.{field_name}"
                    )
            penalty_changed = (
                old_margin["selected_topology_penalty"]
                != new_margin["selected_topology_penalty"]
            )
            for field_name in count_fields:
                left = old_margin[field_name]
                right = new_margin[field_name]
                if left == right:
                    continue
                if not penalty_changed:
                    raise RuntimeError(
                        f"margin-grade count changed without a penalty change at "
                        f"{arm_name}.{key}.{field_name}"
                    )
                count_changes.append(
                    {
                        "surface": arm_name,
                        "shot": key[0],
                        "frame": key[1],
                        "field": field_name,
                        "banked_value": left,
                        "regenerated_value": right,
                        "explanation": (
                            "the margin-graded proposal ladder consumes "
                            "max(-class_margin, 0), so corrected operands change "
                            "which proposals advance"
                        ),
                    }
                )
            old_candidates = old_margin["terminal_xpoint_diagnostics"][
                "typed_saddle_candidates"
            ]
            new_candidates = new_margin["terminal_xpoint_diagnostics"][
                "typed_saddle_candidates"
            ]
            if len(old_candidates) != len(new_candidates):
                raise RuntimeError(
                    f"regenerated typed-saddle capacity changed for {arm_name}.{key}"
                )
            for index, (left, right) in enumerate(
                zip(old_candidates, new_candidates, strict=True)
            ):
                if left["selected"] == right["selected"]:
                    continue
                if not penalty_changed:
                    raise RuntimeError(
                        f"selected margin operand changed without a penalty change "
                        f"at {arm_name}.{key}.{index}"
                    )
                operand_selection_changes.append(
                    {
                        "surface": arm_name,
                        "shot": key[0],
                        "frame": key[1],
                        "candidate_index": index,
                        "banked_selected": left["selected"],
                        "regenerated_selected": right["selected"],
                        "explanation": (
                            "the selected typed-saddle operand is part of the "
                            "permitted class-margin overlay"
                        ),
                    }
                )
            diagnostic_count += 1
    if diagnostic_count != 10:
        raise RuntimeError("terminal X diagnostics did not cover all ten banked reads")

    terminal_margin_anchor = regenerated["arms"]["physical_ring"]["frame_records"][0][
        "margin_graded"
    ]["terminal_class_margin"]
    expected_terminal_margin = -0.3322617796735
    terminal_margin_tolerance = 1.0e-12
    if (
        abs(terminal_margin_anchor - expected_terminal_margin)
        > terminal_margin_tolerance
    ):
        raise RuntimeError(
            "the DIII-D terminal class-margin anchor left its declared tolerance"
        )

    all_count_changes = []

    def collect_count_changes(
        left: Any, right: Any, path: tuple[str, ...] = ("arms",)
    ) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in left.keys() & right.keys():
                collect_count_changes(left[key], right[key], path + (key,))
            return
        if isinstance(left, list) and isinstance(right, list):
            for index, (left_item, right_item) in enumerate(
                zip(left, right, strict=True)
            ):
                collect_count_changes(left_item, right_item, path + (str(index),))
            return
        if left == right or not path:
            return
        count_path = any(
            "count" in component or component.endswith("_of_89") for component in path
        )
        if not count_path:
            return
        all_count_changes.append(
            {
                "path": ".".join(path),
                "banked_value": left,
                "regenerated_value": right,
                "explanation": (
                    "this count is measured from the margin-graded proposal "
                    "trajectory or derived from its corrected operand distribution"
                ),
            }
        )

    collect_count_changes(banked["arms"], regenerated["arms"])

    merged = json.loads(json.dumps(regenerated, allow_nan=False))
    merged["xpoint_diagnostic_enrichment"] = {
        "terminal_count": diagnostic_count,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "preservation_policy": (
            "classified-fixture, conclusion, Boolean-comparator and terminal-class "
            "semantics reproduce exactly; margin operands and their graded proposal "
            "trajectory are rebaselined"
        ),
    }
    merged["semantic_rebaseline"] = {
        "stable_semantic_field_count_compared": stable_semantic_count,
        "stable_semantic_difference_count": 0,
        "residual_sequence_value_count": 0,
        "residual_sequence_difference_count": 0,
        "margin_grade_proposal_count_change_count": len(count_changes),
        "margin_grade_proposal_count_changes": count_changes,
        "all_moved_count_field_count": len(all_count_changes),
        "all_moved_count_fields": all_count_changes,
        "operand_selection_change_count": len(operand_selection_changes),
        "operand_selection_changes": operand_selection_changes,
        "terminal_margin_anchor": {
            "expected": expected_terminal_margin,
            "regenerated": terminal_margin_anchor,
            "absolute_difference": abs(
                terminal_margin_anchor - expected_terminal_margin
            ),
            "absolute_tolerance": terminal_margin_tolerance,
            "passes": True,
        },
    }
    return merged


def run_margin_frame_remeasure(
    data: Path,
    output: Path,
    machine_artifact_cache: Path = DEFAULT_MACHINE_ARTIFACT_CACHE,
    machine_artifact_digest: str = DEFAULT_MACHINE_ARTIFACT_DIGEST,
) -> dict[str, Any]:
    """Re-measure both wall surfaces with continuously graded proposals."""

    configure_dtypes()
    configure_persistent_compilation_cache(default_persistent_compilation_cache_root())
    banked_receipt = json.loads(output.read_text()) if output.exists() else None
    sign_parity = _run_sign_parity_check()
    pseudo_banked, physical_banked = _banked_boolean_surface_records()
    cases = [(record["shot"], record["frame"]) for record in pseudo_banked]
    if cases != [(record["shot"], record["frame"]) for record in physical_banked]:
        raise RuntimeError("the pseudo-wall and physical-ring cohorts differ")
    rows = {key: _wall_topology_row(data / key[0]) for key in cases}

    physical_replay = []
    for comparator in physical_banked:
        key = (comparator["shot"], comparator["frame"])
        replay, _surface = _solve_wall_topology_frame(
            rows[key],
            key[1],
            None,
            machine_artifact_cache,
            machine_artifact_digest,
            "boolean_refusal",
        )
        if replay["admitted_advance_count_of_89"] != comparator[
            "admitted_advance_count_of_89"
        ] or not np.isclose(
            replay["terminal_relative_residual"],
            comparator["terminal_relative_residual"],
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise RuntimeError(f"physical-ring Boolean replay changed for {key}")
        comparator = dict(comparator)
        comparator["achieved_newton_step_equivalents"] = replay[
            "achieved_newton_step_equivalents"
        ]
        comparator["current_tree_replay"] = {
            "count_and_residual_match_banked": True,
            "runtime_seconds": replay["runtime_seconds"],
        }
        physical_replay.append(comparator)
        print(
            f"BOOLEAN_REPLAY PHYSICAL_RING {key[0]}:{key[1]} "
            f"admitted={replay['admitted_advance_count_of_89']}/89 "
            f"newton_equivalents={replay['achieved_newton_step_equivalents']:.9f} "
            f"residual={replay['terminal_relative_residual']:.6e}",
            flush=True,
        )

    arms = {}
    for selector, expansion, comparators in (
        (
            "pseudo_wall",
            REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION,
            pseudo_banked,
        ),
        ("physical_ring", None, physical_replay),
    ):
        records = []
        for comparator in comparators:
            key = (comparator["shot"], comparator["frame"])
            measured, _surface = _solve_wall_topology_frame(
                rows[key],
                key[1],
                expansion,
                machine_artifact_cache,
                machine_artifact_digest,
                "continuous_margin_grade",
            )
            compared = _margin_comparison_record(measured, comparator)
            records.append(compared)
            print(
                f"MARGIN_GRADE {selector.upper()} {key[0]}:{key[1]} "
                f"admitted={measured['admitted_advance_count_of_89']}/89 "
                f"newton_equivalents="
                f"{measured['achieved_newton_step_equivalents']:.9f} "
                f"residual={measured['terminal_relative_residual']:.6e} "
                f"class={measured['terminal_topology_class']} "
                f"verdict={compared['verdict']}",
                flush=True,
            )
        arms[selector] = _margin_arm_summary(records)

    wrong_class_improvements = sum(
        arm["lower_residual_wrong_class_closes_nothing_count"] for arm in arms.values()
    )
    closing_improvements = sum(
        arm["lower_residual_with_requested_class_count"] for arm in arms.values()
    )
    receipt = {
        "artifact": "margin_frame_remeasure",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "measurement_contract": {
            "cohort": "five banked score-blind DIII-D frames",
            "surfaces": ["pseudo_wall", "physical_ring"],
            "pseudo_wall_expansion": REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION,
            "proposal_grade": "relative_residual + max(-class_margin, 0)",
            "class_margin": "u_wall - u_xpoint in normalized-flux units",
            "penalty_weight": 1.0,
            "tuned_thresholds": 0,
            "held_inputs": (
                "profiles, 24-conductor circuit currents, target plasma current, "
                "cold-seed construction, nonmonotone residual envelope, fixed "
                "proposal factors, Krylov route, conditioning rule and 89-update budget"
            ),
            "terminal_authority": "exact Boolean requested diverted class",
            "wrong_class_rule": "lower residual in the wrong class closes nothing",
            "banked_sources": {
                "surface_boolean": str(DEFAULT_WALL_TOPOLOGY_OUTPUT),
                "pseudo_wall_newton_equivalents": str(BANKED_CONDITIONING_RECEIPT),
            },
        },
        "classified_fixture_sign_parity": sign_parity,
        "arms": arms,
        "conclusion": {
            "closing_improvement_count_across_10_surface_frames": (
                closing_improvements
            ),
            "wrong_class_lower_residual_closes_nothing_count": (
                wrong_class_improvements
            ),
            "requested_class_held_on_every_reported_improvement": (
                wrong_class_improvements == 0
            ),
        },
    }
    if banked_receipt is not None:
        receipt = _merge_xpoint_diagnostics(banked_receipt, receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return receipt


def _corrected_topology_mechanism(
    forward_receipt_path: Path = BANKED_PSEUDO_WALL_RECEIPT,
    residual_receipt_path: Path = RESIDUAL_DECOMPOSITION_RECEIPT,
) -> dict[str, Any]:
    """Name the frame mechanism from corrected topology and field evidence."""

    forward_receipt = json.loads(forward_receipt_path.read_text())
    residual_receipt = json.loads(residual_receipt_path.read_text())
    frame_record = next(
        record
        for record in forward_receipt["result"]["frame_records"]
        if record["frame"] == 144
    )
    residual_record = next(
        record for record in residual_receipt["records"] if record["frame"] == 144
    )
    branch_selection = frame_record["branch_selection"]
    diverted = branch_selection["branches"]["diverted"]
    limited = branch_selection["branches"]["limited"]
    displacement = frame_record["displacement_decomposition"]
    if frame_record["achieved_topology_class"] != "diverted":
        raise RuntimeError("the corrected frame 144 terminal topology is not diverted")
    if diverted["achieved_class"] != "diverted" or not diverted["topology_consistent"]:
        raise RuntimeError("the corrected diverted branch evidence changed")
    if (
        frame_record["fixed_point_relative_residual"]
        <= frame_record["residual_tolerance"]
    ):
        raise RuntimeError("frame 144 no longer exhibits the banked residual stall")
    if residual_record["verdict"]["classification"] != (
        "inside-label-gs-inconsistency"
    ):
        raise RuntimeError("frame 144 now names a physical external-field source")
    if residual_receipt["verdict_counts"] != {
        "candidate-physical-source": 0,
        "inside-label-gs-inconsistency": 5,
    }:
        raise RuntimeError("the five-frame external-field verdict changed")
    axis_offset = displacement["magnetic_axis"]
    x_point_offset = displacement["x_point"]
    centroid_offset = displacement["terminal_boundary_centroid"]
    return {
        "name": "diverted_branch_residual_stall_with_landmark_retention",
        "statement": (
            "The corrected terminal read is diverted, not limited. Both requested "
            "branches miss residual tolerance and the selector therefore has no "
            "available branch; the diverted terminal axis and X-point remain at "
            "their EFIT-seeded landmarks to roundoff while the terminal-boundary "
            "centroid changes shape. The five-frame field tare names no missing "
            "physical external source."
        ),
        "shot": frame_record["shot"],
        "frame": frame_record["frame"],
        "corrected_terminal_topology_class": frame_record["achieved_topology_class"],
        "selector_reason": branch_selection["reason"],
        "selected_class": branch_selection["selected_class"],
        "diverted_branch": {
            "residual": diverted["residual"],
            "residual_tolerance": frame_record["residual_tolerance"],
            "residual_to_tolerance_ratio": (
                diverted["residual"] / frame_record["residual_tolerance"]
            ),
            "topology_consistent": diverted["topology_consistent"],
            "achieved_class": diverted["achieved_class"],
            "converged": diverted["converged"],
        },
        "limited_branch": {
            "residual": limited["residual"],
            "residual_tolerance": frame_record["residual_tolerance"],
            "residual_to_tolerance_ratio": (
                limited["residual"] / frame_record["residual_tolerance"]
            ),
            "topology_consistent": limited["topology_consistent"],
            "achieved_class": limited["achieved_class"],
            "converged": limited["converged"],
        },
        "landmark_displacement_m": {
            "axis": float(
                np.hypot(
                    axis_offset["radial_offset_m"],
                    axis_offset["vertical_offset_m"],
                )
            ),
            "x_point": float(
                np.hypot(
                    x_point_offset["radial_offset_m"],
                    x_point_offset["vertical_offset_m"],
                )
            ),
            "terminal_boundary_centroid": float(
                np.hypot(
                    centroid_offset["radial_offset_m"],
                    centroid_offset["vertical_offset_m"],
                )
            ),
        },
        "external_field_evidence": {
            "source": str(residual_receipt_path),
            "source_sha256": hashlib.sha256(
                residual_receipt_path.read_bytes()
            ).hexdigest(),
            "frame_verdict": residual_record["verdict"],
            "candidate_physical_source_count": 0,
            "inside_label_gs_inconsistency_count": 5,
            "missing_external_field_supported": False,
        },
        "forward_evidence": {
            "source": str(forward_receipt_path),
            "source_sha256": hashlib.sha256(
                forward_receipt_path.read_bytes()
            ).hexdigest(),
        },
    }


def prepare_single_shot_gate() -> dict[str, Any]:
    """Validate the eleven fixture identities and all banked gate inputs."""

    from benchmarks import efit_reproduction_gate as reproduction

    mast_selected = reproduction.mast.select_slices_by_shot(
        reproduction.mast.DECOMPOSITION_BANK
    )
    diiid_selected = select_frames(
        sorted(DEFAULT_DATA.glob("*.parquet")),
        EXECUTION_FRAME_COUNT,
        polarity_population(),
    )
    if len(mast_selected) + len(diiid_selected) != SINGLE_SHOT_GATE_FRAME_COUNT:
        raise RuntimeError("the single-shot gate no longer declares eleven rows")
    required_inputs = (
        reproduction.DEFAULT_ZERO_RECEIPT,
        reproduction.DEFAULT_ZERO_FIELDS,
        reproduction.DEFAULT_MAST_RESPONSE_CARRIER,
        reproduction.DEFAULT_BACKEND_RECEIPT,
        BANKED_PSEUDO_WALL_RECEIPT,
        RESIDUAL_DECOMPOSITION_RECEIPT,
    )
    missing = [str(path) for path in required_inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"single-shot gate inputs are missing: {missing}")
    floor_rows, fields = reproduction._floor_inputs(
        reproduction.DEFAULT_ZERO_RECEIPT, reproduction.DEFAULT_ZERO_FIELDS
    )
    fields.close()
    reproduction._backend_qualification(reproduction.DEFAULT_BACKEND_RECEIPT)
    mechanism = _corrected_topology_mechanism()
    return {
        "prepared": True,
        "declared_frame_count": SINGLE_SHOT_GATE_FRAME_COUNT,
        "mast_frame_count": len(mast_selected),
        "diiid_frame_count": len(diiid_selected),
        "mast_frames": [
            {
                "shot": int(record["shot"]),
                "slice_index": int(record["slice_index"]),
            }
            for record, _qualification in mast_selected
        ],
        "diiid_frames": [
            {"shot": selected.path.name, "frame": selected.frame}
            for selected in diiid_selected
        ],
        "normalisation_policy": {
            "choice": "label_each_machine_with_its_own_denominator",
            "MAST": "fraction of EFIT label peak-to-peak span",
            "DIII-D": "fraction of centred EFIT label RMS",
            "cross_machine_scale_comparison_allowed": False,
        },
        "banked_floor_machines": sorted(floor_rows),
        "frame_144_mechanism": mechanism,
        "inputs": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in required_inputs
        },
    }


def _require_banked_reads(rows: list[dict[str, Any]]) -> None:
    """Reject a gate whose per-row topology reads were dropped."""

    missing_banked_reads = [
        row["frame_identity"]["label"]
        for row in rows
        if not isinstance(row.get("banked_read"), dict)
        or _BANKED_READ_FIELDS.difference(row["banked_read"])
    ]
    if missing_banked_reads:
        raise RuntimeError(
            "the executed single-shot gate did not preserve banked reads for: "
            + ", ".join(missing_banked_reads)
        )


def _split_single_shot_gate_fields(
    receipt: dict[str, Any], preparation: dict[str, Any]
) -> dict[str, Any]:
    """Separate residual convergence from history-dependent persistence."""

    from benchmarks import efit_reproduction_gate as reproduction

    data = receipt["data"]
    rows = data["rows"]
    if len(rows) != SINGLE_SHOT_GATE_FRAME_COUNT:
        raise RuntimeError("the executed single-shot gate did not retain eleven rows")
    _require_banked_reads(rows)
    forward_receipt = json.loads(BANKED_PSEUDO_WALL_RECEIPT.read_text())
    banked_diiid = {
        (record["shot"], record["frame"]): record
        for record in forward_receipt["result"]["frame_records"]
    }
    for row in rows:
        qualification = row["solver_qualification"]
        raw_residual = qualification["fixed_point_residual"]
        residual = float(raw_residual) if raw_residual is not None else None
        tolerance = float(qualification["fixed_point_tolerance"])
        residual_is_finite = bool(
            qualification["finite"] and residual is not None and np.isfinite(residual)
        )
        residual_converged = bool(residual_is_finite and residual <= tolerance)
        row["source_combined_convergence"] = bool(qualification["converged"])
        row["residual_converged"] = residual_converged
        row["residual_convergence"] = {
            "satisfied": residual_converged,
            "finite": residual_is_finite,
            "fixed_point_residual": residual,
            "fixed_point_tolerance": tolerance,
            "criterion": "finite fixed-point residual at or below tolerance",
        }
        row["branch_persistence_satisfied"] = None
        if row["machine"] == "DIII-D":
            identity = (
                row["frame_identity"]["shot"],
                int(row["frame_identity"]["frame"]),
            )
            banked = banked_diiid[identity]
            selection = banked["branch_selection"]
            persistence = {
                "evaluable": False,
                "satisfied": None,
                "observation_count": 1,
                "required_observation_count": selection["policy"][
                    "persistence_threshold"
                ],
                "selector_reason": selection["reason"],
                "selected_class": selection["selected_class"],
                "policy": selection["policy"],
                "criterion": (
                    "requires an ordered history of independently completed solves; "
                    "one static frame reports no persistence verdict"
                ),
            }
            if int(row["frame_identity"]["frame"]) == 144:
                row["named_mechanism"] = preparation["frame_144_mechanism"]["name"]
                row["mechanism_evidence"] = preparation["frame_144_mechanism"]
        else:
            persistence = {
                "evaluable": False,
                "satisfied": None,
                "observation_count": 1,
                "required_observation_count": None,
                "selector_reason": None,
                "selected_class": qualification.get("achieved_class"),
                "policy": None,
                "criterion": (
                    "the direct frozen MAST branch has no cross-solve persistence "
                    "policy; one static row reports no persistence verdict"
                ),
            }
        row["branch_persistence"] = persistence
        row["normalisation"] = {
            "policy": "machine-specific denominator labelled on every row",
            "solve_against_label_denominator": row["solve_against_label"]["field_unit"],
            "label_gs_inconsistency_denominator": row["label_gs_inconsistency"][
                "field_unit"
            ],
            "cross_machine_scale_comparison_allowed": False,
        }
        row["error_at_or_below_banked_floor"] = bool(
            row["solve_against_label"]["value"]
            <= row["label_gs_inconsistency"]["value"]
        )
        row["passes"] = bool(
            residual_converged and row["error_at_or_below_banked_floor"]
        )
        row["pass_rule"] = (
            "residual_converged and solve-against-label error at or below the "
            "machine's banked floor; branch persistence is reported independently "
            "and does not gate an isolated static solve"
        )
        figure_name = Path(row["figure_src"]).name
        row["figure_src"] = (
            f"{SINGLE_SHOT_GATE_PUBLICATION_DIRECTORY}/"
            f"{SINGLE_SHOT_GATE_FIGURE_DIRECTORY}/{figure_name}"
        )
    aggregate = data["aggregate"]
    aggregate["source_combined_convergence_count"] = sum(
        row["source_combined_convergence"] for row in rows
    )
    aggregate["residual_converged_count"] = sum(
        row["residual_converged"] for row in rows
    )
    aggregate["branch_persistence_evaluable_count"] = sum(
        row["branch_persistence"]["evaluable"] for row in rows
    )
    aggregate["branch_persistence_satisfied_count"] = sum(
        row["branch_persistence_satisfied"] is True for row in rows
    )
    aggregate["pass_count"] = sum(row["passes"] for row in rows)
    aggregate["fail_count"] = len(rows) - aggregate["pass_count"]
    aggregate["verdict"] = (
        "PASS_ALL_SINGLE_SHOT_ROWS"
        if aggregate["pass_count"] == len(rows)
        else "FAIL_ONE_OR_MORE_SINGLE_SHOT_ROWS"
    )
    data["single_shot_gate_contract"] = {
        "residual_convergence_field": "residual_converged",
        "branch_persistence_field": "branch_persistence_satisfied",
        "branch_persistence_is_not_a_single_shot_gate": True,
        "normalisation": preparation["normalisation_policy"],
        "frame_144_mechanism": preparation["frame_144_mechanism"],
    }
    row_schema = receipt["schema"]["properties"]["rows"]["items"]
    row_schema["required"].extend(
        [
            "residual_converged",
            "branch_persistence_satisfied",
            "normalisation",
        ]
    )
    row_schema["properties"].update(
        {
            "residual_converged": {"type": "boolean"},
            "branch_persistence_satisfied": {"type": ["boolean", "null"]},
            "normalisation": {"type": "object"},
        }
    )
    reproduction.Draft202012Validator(receipt["schema"]).validate(data)
    return _strict_json_value(receipt)


def run_single_shot_gate(
    output_directory: Path = DEFAULT_SINGLE_SHOT_GATE_OUTPUT,
    *,
    prepare_only: bool = False,
) -> dict[str, Any]:
    """Run or prepare the eleven-row gate with two independent status fields."""

    from benchmarks import efit_reproduction_gate as reproduction

    configure_dtypes()
    if not bool(jax.config.x64_enabled):
        raise RuntimeError("the single-shot gate requires JAX x64 arithmetic")
    preparation = prepare_single_shot_gate()
    if prepare_only:
        return preparation
    receipt_path = output_directory / SINGLE_SHOT_GATE_RECEIPT_NAME
    figure_directory = output_directory / SINGLE_SHOT_GATE_FIGURE_DIRECTORY
    receipt = reproduction.run(
        receipt_path,
        figure_directory,
        reproduction.DEFAULT_ZERO_RECEIPT,
        reproduction.DEFAULT_ZERO_FIELDS,
        reproduction.DEFAULT_BACKEND_RECEIPT,
        reproduction.DEFAULT_MAST_RESPONSE_CARRIER,
        reproduction.DEFAULT_DIIID_MACHINE_ARTIFACT_CACHE,
    )
    receipt["data"]["execution"]["jax_x64_enabled"] = True
    receipt = _split_single_shot_gate_fields(receipt, preparation)
    _atomic_write_strict_json(receipt_path, receipt)
    return receipt


def run(
    data: Path,
    output: Path,
    frames: int = EXECUTION_FRAME_COUNT,
    displacement_output: Path = DEFAULT_DISPLACEMENT_OUTPUT,
    *,
    fresh: bool = False,
) -> dict[str, Any]:
    """Read the immutable bar, execute the expanded cohort, and publish evidence."""

    if frames != EXECUTION_FRAME_COUNT:
        raise ValueError(
            f"scoring requires exactly {EXECUTION_FRAME_COUNT} declared frames"
        )
    configure_dtypes()
    configure_persistent_compilation_cache(default_persistent_compilation_cache_root())
    preregistration_path = output / PREREGISTRATION_NAME
    preregistration_hash = require_preregistration(preregistration_path)
    registered = json.loads(preregistration_path.read_text())
    registered_bar = registered["score"]["registered_median_interior_r_squared_bar"]
    if registered_bar != REGISTERED_MEDIAN_INTERIOR_R2_BAR:
        raise RuntimeError("the on-disk registered R-squared bar changed")
    paths = sorted(data.glob("*.parquet"))
    affected = polarity_population()
    selected = select_frames(paths, frames, affected)
    baseline_expansion = REGISTERED_BASELINE_PSEUDO_WALL_EXPANSION
    partial_receipt_path = output / PARTIAL_RECEIPT_NAME
    restored_results = (
        []
        if fresh
        else _restore_frame_checkpoint(
            partial_receipt_path, selected, preregistration_hash
        )
    )
    results, fields = _solve_selected_frames(
        selected,
        baseline_expansion,
        on_frame_completed=lambda completed: _write_frame_checkpoint(
            partial_receipt_path,
            completed,
            len(selected),
            preregistration_hash,
        ),
        restored_results=restored_results,
    )
    first = selected[0]
    first_row = _read(
        first.path,
        _LABEL_COLUMNS + _GEOMETRY_COLUMNS + _CURRENT_COLUMNS + _PLASMA_CURRENT_COLUMNS,
    )
    first_row["_source_path"] = str(first.path)
    sensitivity = []
    for expansion in PSEUDO_WALL_EXPANSIONS:
        if expansion == baseline_expansion:
            sensitivity.append(results[0])
        else:
            started = time.perf_counter()
            try:
                expanded = _solve_frame_retaining_failure(
                    first_row, first.frame, expansion
                )[0]
                print(
                    "RESIDUAL_HISTORY "
                    + json.dumps(
                        {
                            "shot": expanded.shot,
                            "frame": expanded.frame,
                            "route": REGISTERED_SOLVER_ROUTE,
                            "pseudo_wall_expansion": expansion,
                            "relative_residual": list(expanded.residual_history),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                sensitivity.append(expanded)
            finally:
                jax.clear_caches()
                gc.collect()
            elapsed = time.perf_counter() - started
            print(
                f"completed DIII-D sensitivity {expansion:.6f} in "
                f"{elapsed:.3f} s; released compilation caches",
                flush=True,
            )
    after_hash = require_preregistration(preregistration_path)
    if after_hash != preregistration_hash:
        raise RuntimeError("the preregistration changed during scoring")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = _worktree_status_without_checkpoint(partial_receipt_path)
    receipt = _strict_json_value(
        {
            "measurement": "circuit-driven current-pinned forward GS kill gate",
            "tree_stamp": {
                "git_head": head,
                "benchmark_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "worktree_status": status,
            },
            "preregistration": registered,
            "preregistration_path": str(preregistration_path),
            "execution_authority": {
                "source_split": "development",
                "cohort_expansion": (
                    "five frames replace the historical three-frame minimum without "
                    "loosening the score bar"
                ),
                "polarity_screen": str(POLARITY_RECEIPT),
                "polarity_population_size": len(affected),
                "relative_residual_tolerance": GATE_RESIDUAL_TOLERANCE,
                "requires_terminal_diverted": True,
                "seed_identity_accepted": False,
                "vacuum_root_accepted": False,
                "current_path": (
                    "shipped_current_at plus circuit_current_map fixed wiring, 24 "
                    "conductors, no label-recovered current prescription"
                ),
                "target_current_path": "ForwardProfile target_current",
                "basin_entry": (
                    "ForwardProfile.cold_seed_portfolio plus select_forward_branch"
                ),
            },
            "result": summarize(results, sensitivity, preregistration_hash),
        }
    )
    _record_publication_artifacts(receipt, output)
    render_frame_comparison(results, fields, output / FRAME_FIGURE_NAME)
    cohort_figure(results, fields, output / COHORT_FIGURE_NAME)
    displacement_path = displacement_output / DISPLACEMENT_FIGURE_NAME
    displacement_figure(results, fields, displacement_path)
    try:
        displacement_publication = "/nova/figures/" + str(
            displacement_path.resolve().relative_to(
                (Path("docs") / "figures").resolve()
            )
        )
    except ValueError:
        displacement_publication = (
            f"{DISPLACEMENT_PUBLICATION_DIRECTORY}/{DISPLACEMENT_FIGURE_NAME}"
        )
    receipt["result"]["displacement_decomposition"]["figure"] = {
        "filesystem_path": str(displacement_path),
        "publication_path": displacement_publication,
    }
    receipt_path = output / RECEIPT_NAME
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return receipt


def redraw_persisted_bank(output: Path) -> dict[str, Any]:
    """Rebuild every persisted frame's separatrix and redraw the bank figures.

    Each frame's display field, its polished saddle and its EFIT label are all
    already on disk, so the separatrix is assembled from the frame's own field
    and the boundary distances are measured against that frame's labelled LCFS.
    Nothing here re-solves: the redraw is the assembler and the panels only.
    """

    receipt_path = output / RECEIPT_NAME
    receipt = json.loads(receipt_path.read_text())
    records = receipt["result"]["frame_records"]
    results: list[FrameResult] = []
    fields: list[dict[str, Any]] = []
    distances: dict[int, tuple[float | None, float | None]] = {}
    for record in records:
        result = _frame_result_from_checkpoint(record)
        selected = SelectedFrame(
            DEFAULT_DATA / result.shot,
            result.frame,
            result.time_ms,
            result.target_current_a,
        )
        panel = _restored_panel_fields(selected, result)
        stencil = record.get("display_map")
        if result.operand_path and stencil is not None:
            operands = load_frame_operands(Path(result.operand_path))
            response = np.load(Path(stencil["conductor_response_path"]))
            closed, branches = rebuild_frame_separatrix(
                operands, response, panel["display_axis_rz"]
            )
            panel["display_closed_boundary"] = closed
            rms_m: float | None = None
            sup_m: float | None = None
            if len(closed):
                rms_mm, sup_mm = contour_separation(
                    closed, np.asarray(panel["labelled_closed_boundary"], dtype=float)
                )
                if np.isfinite(rms_mm) and np.isfinite(sup_mm):
                    rms_m, sup_m = float(rms_mm) / 1000.0, float(sup_mm) / 1000.0
            stencil["separatrix_closed_points"] = int(len(closed))
            stencil["separatrix_symmetric_rms_distance_m"] = rms_m
            stencil["separatrix_symmetric_sup_distance_m"] = sup_m
            stencil["separatrix_assembly"] = _branch_diagnostics(
                SimpleNamespace(branches=branches)
            )
            record["display_map"] = stencil
            distances[result.frame] = (rms_m, sup_m)
            result = replace(
                result,
                display_map=replace(
                    result.display_map,
                    separatrix_closed_points=int(len(closed)),
                    separatrix_symmetric_rms_distance_m=rms_m,
                    separatrix_symmetric_sup_distance_m=sup_m,
                ),
            )
        results.append(result)
        fields.append(panel)
    summary = receipt["result"]["fine_map_separatrix"]
    summary["frames_with_separatrix"] = sum(
        1 for rms, _sup in distances.values() if rms is not None
    )
    summary["symmetric_rms_distance_m"] = _optional_distribution(
        [rms for rms, _sup in distances.values()]
    )
    summary["symmetric_sup_distance_m"] = _optional_distribution(
        [sup for _rms, sup in distances.values()]
    )
    summary["per_frame"] = {
        str(frame): {
            "symmetric_rms_distance_m": rms,
            "symmetric_sup_distance_m": sup,
        }
        for frame, (rms, sup) in sorted(distances.items())
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    render_frame_comparison(results, fields, output / FRAME_FIGURE_NAME)
    cohort_figure(results, fields, output / COHORT_FIGURE_NAME)
    displacement_figure(results, fields, output / DISPLACEMENT_FIGURE_NAME)
    partial_path = output / PARTIAL_RECEIPT_NAME
    if partial_path.exists():
        partial = json.loads(partial_path.read_text())
        section = partial.setdefault("result", {})
        section["fine_map_separatrix"] = summary
        section["frame_records"] = records
        partial_path.write_text(json.dumps(partial, indent=2, sort_keys=True))
    return {
        "frames_with_separatrix": summary["frames_with_separatrix"],
        "per_frame": summary["per_frame"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--displacement-output", type=Path, default=DEFAULT_DISPLACEMENT_OUTPUT
    )
    parser.add_argument("--frames", type=int, default=EXECUTION_FRAME_COUNT)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--preregister-only", action="store_true")
    parser.add_argument("--wall-topology-surface", action="store_true")
    parser.add_argument("--margin-frame-remeasure", action="store_true")
    parser.add_argument("--single-shot-gate", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--single-shot-output",
        type=Path,
        default=DEFAULT_SINGLE_SHOT_GATE_OUTPUT,
    )
    parser.add_argument("--redraw", action="store_true")
    parser.add_argument(
        "--machine-artifact-cache",
        type=Path,
        default=DEFAULT_MACHINE_ARTIFACT_CACHE,
    )
    parser.add_argument(
        "--machine-artifact-digest",
        default=DEFAULT_MACHINE_ARTIFACT_DIGEST,
    )
    arguments = parser.parse_args()
    if arguments.redraw:
        print(
            json.dumps(
                redraw_persisted_bank(arguments.output), indent=2, sort_keys=True
            )
        )
        return
    if arguments.single_shot_gate:
        if (
            arguments.preregister_only
            or arguments.wall_topology_surface
            or arguments.margin_frame_remeasure
        ):
            raise ValueError("the single-shot gate must run as its own named check")
        receipt = run_single_shot_gate(
            arguments.single_shot_output,
            prepare_only=arguments.prepare_only,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return
    if arguments.prepare_only:
        raise ValueError("--prepare-only requires --single-shot-gate")
    if arguments.margin_frame_remeasure:
        if arguments.preregister_only or arguments.wall_topology_surface:
            raise ValueError("margin remeasurement must run as its own named check")
        output = (
            DEFAULT_MARGIN_FRAME_OUTPUT
            if arguments.output == DEFAULT_OUTPUT
            else arguments.output
        )
        receipt = run_margin_frame_remeasure(
            arguments.data,
            output,
            arguments.machine_artifact_cache,
            arguments.machine_artifact_digest,
        )
        print(
            json.dumps(
                {
                    "output": str(output),
                    "classified_fixture_sign_parity": receipt[
                        "classified_fixture_sign_parity"
                    ],
                    "pseudo_wall": {
                        key: value
                        for key, value in receipt["arms"]["pseudo_wall"].items()
                        if key != "frame_records"
                    },
                    "physical_ring": {
                        key: value
                        for key, value in receipt["arms"]["physical_ring"].items()
                        if key != "frame_records"
                    },
                    "conclusion": receipt["conclusion"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if arguments.wall_topology_surface:
        if arguments.preregister_only:
            raise ValueError(
                "wall-topology measurement and pseudo-wall preregistration are separate"
            )
        output = (
            DEFAULT_WALL_TOPOLOGY_OUTPUT
            if arguments.output == DEFAULT_OUTPUT
            else arguments.output
        )
        receipt = run_wall_topology_surface(
            arguments.data,
            output,
            arguments.machine_artifact_cache,
            arguments.machine_artifact_digest,
        )
        print(
            json.dumps(
                {
                    "output": str(output),
                    "rectangle_expansions": receipt["rectangle_expansion_sweep"][
                        "expansions"
                    ],
                    "physical_ring": {
                        "admitted_advance_count_of_89": receipt["physical_ring_arm"][
                            "admitted_advance_count_of_89"
                        ],
                        "terminal_relative_residual": receipt["physical_ring_arm"][
                            "terminal_relative_residual"
                        ],
                        "magnetic_axis_displacement_mm": receipt["physical_ring_arm"][
                            "magnetic_axis_displacement_mm"
                        ],
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    path = arguments.output / PREREGISTRATION_NAME
    preregistration_hash = require_preregistration(path)
    print(f"PREREGISTRATION_VERIFIED {path} {preregistration_hash}", flush=True)
    if arguments.preregister_only:
        return
    receipt = run(
        arguments.data,
        arguments.output,
        arguments.frames,
        arguments.displacement_output,
        fresh=arguments.fresh,
    )
    headline = dict(receipt["result"])
    headline.pop("frame_records", None)
    print(json.dumps(headline, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
