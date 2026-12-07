"""The parity gate reads a machine description and the entry's solve inputs.

The gate takes one corrected payload, the reconstruction components a machine
adapter builds, and an independent reference record.  These tests hold it to
what the base route was validated on: on the reference shot's entry the
payload-derived outputs equal those from the archive payload projected onto the
same quantities, the returned score names exactly the absent quantities, and an
entry stripped of its optional records still completes with every one of them
named.

The control is a coil current perturbed in the written entry: it reaches the
payload the gate scores, so the equality above is not vacuous.  A perturbed
turn count does not reach this gate -- its payload is corrected amperes and
tesla, never ampere-turn weights -- and that is asserted too, because the
control inherited from the adjacent flux-loop check names a quantity this
reader never forms.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import nova.imas.parity_chain as chain_module
from nova_ingest.mast_catalog_geometry import MachineGeometryRegistry
from nova.imas.dataset import open_db_entry
from nova.imas.entry_solve_inputs import (
    ABSENT_CANDIDATE_SETTINGS,
    ABSENT_CHANNEL_IDENTITY,
    ABSENT_DISPOSITIONS,
    ABSENT_SOURCE_PROVENANCE,
    EntrySolveInputs,
)
from nova.imas.reconstruction_loop import RECONSTRUCTION_OCCURRENCE
from nova_ingest.mast_description import REPRESENTATIVE_SHOT, publish_refined_artifact
from nova_ingest.mast_solve_input_ids import (
    build_solve_input_map,
    fill_solve_inputs,
    open_verified_description,
)
from nova.imas.solve_inputs import (
    SHOT_STORE,
    read_corrected_solve_inputs,
    read_solve_inputs,
)
from nova.imas.parity_chain import TopologyLabels, read_parity_chain_inputs
from nova.imas.parity_gate import ProductionShotScore, score_shot
from nova.imas.parity_tolerances import ScorecardField
from nova.imas.reference_parity import ReferenceGeometry
from nova.jax.config import Precision

REFERENCE_SHOT = 21978
SUBSET = (0, 3750, 7499)
RELATIVE_TOLERANCE = 1.0e-12
GRID = 8
CELLS = GRID * GRID

_needs_store = pytest.mark.skipif(
    not Path(SHOT_STORE).is_dir(), reason=f"no MAST store at {SHOT_STORE}"
)


def _write_entry(ids, path, *, dd_version, extra_occurrences=()):
    """Write a whole description beside the requested occurrences and reopen it."""

    uri = f"imas:hdf5?path={Path(path)}"
    entry = open_db_entry(uri, "x", dd_version=dd_version)
    try:
        for name, node in ids.items():
            entry.put(node)
        for name, occurrence, node in extra_occurrences:
            entry.put(node, occurrence)
    finally:
        entry.close()
    reopened = open_db_entry(uri, "r", dd_version=dd_version)
    try:
        result = {name: reopened.get(name) for name in ids}
        for name, occurrence, _ in extra_occurrences:
            result[(name, occurrence)] = reopened.get(name, occurrence)
    finally:
        reopened.close()
    return result


def _serve(
    reference: Path,
    *,
    perturb_family: str | None = None,
    perturb_current_family: str | None = None,
):
    """Fill the reference shot into a fresh description and reopen what it wrote.

    ``perturb_family`` moves one coil set's stated turn count by one before the
    dynamic fields are filled.  ``perturb_current_family`` adds one ampere to
    the first written sample of one coil's current after the fill, which is the
    quantity this gate actually reads.
    """

    artifact = publish_refined_artifact(reference / "refined")
    description = open_verified_description(artifact)
    if perturb_family is not None:
        for coil in description.ids["pf_active"].coil:
            if str(coil.name) != perturb_family:
                continue
            for element in coil.element:
                element.turns_with_sign = float(element.turns_with_sign) + 1.0
                element.turns_with_sign_error_upper = (
                    float(element.turns_with_sign_error_upper) + 1.0
                )
    registry = MachineGeometryRegistry.default().select(REPRESENTATIVE_SHOT)
    families = registry.configuration.geometry["magnetics"]["poloidal_probes"]
    source_map = build_solve_input_map(description, families, shot=REFERENCE_SHOT)
    signals = read_solve_inputs(source_map, REFERENCE_SHOT)
    fill = fill_solve_inputs(description.ids, signals, signals.source_map)
    assert fill.reconstruction is not None
    if perturb_current_family is not None:
        for coil in description.ids["pf_active"].coil:
            if str(coil.name) != perturb_current_family:
                continue
            samples = np.asarray(coil.current.data, dtype=float).copy()
            samples[0] = samples[0] + 1.0
            coil.current.data = samples
            break
        else:
            raise AssertionError(f"no coil named {perturb_current_family!r}")
    reopened = _write_entry(
        description.ids,
        reference / "served",
        dd_version=description.dd_version,
        extra_occurrences=(
            ("magnetics", RECONSTRUCTION_OCCURRENCE, fill.reconstruction),
        ),
    )
    return reopened, description, registry


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """Return the reference entry, the description it was copied from, its registry."""

    return _serve(tmp_path_factory.mktemp("parity_gate_entry"))


@pytest.fixture(scope="module")
def entry_inputs(served) -> EntrySolveInputs:
    """Return the reference shot's corrected slices read from its entry."""

    reopened, _, _ = served
    return read_parity_chain_inputs(reopened, shot=REFERENCE_SHOT)


@pytest.fixture(scope="module")
def archive_inputs(entry_inputs) -> EntrySolveInputs:
    """Return the archive payload projected onto the entry's channels, entry order."""

    archive = read_corrected_solve_inputs(REFERENCE_SHOT)
    assert set(entry_inputs.coil_channels) <= set(archive.coil_channels)
    assert set(entry_inputs.sensor_channels) <= set(archive.sensor_channels)
    coil_index = [
        archive.coil_channels.index(name) for name in entry_inputs.coil_channels
    ]
    sensor_index = [
        archive.sensor_channels.index(name) for name in entry_inputs.sensor_channels
    ]
    return replace(
        archive,
        coil_channels=entry_inputs.coil_channels,
        coil_currents_a=archive.coil_currents_a[:, coil_index],
        sensor_channels=entry_inputs.sensor_channels,
        sensor_signals=archive.sensor_signals[:, sensor_index],
        sensor_units=tuple(archive.sensor_units[index] for index in sensor_index),
    )


def _subset(inputs: EntrySolveInputs) -> EntrySolveInputs:
    index = np.asarray([i for i in SUBSET if i < inputs.slice_count], dtype=int)
    return replace(
        inputs,
        time_s=inputs.time_s[index],
        coil_currents_a=inputs.coil_currents_a[index],
        sensor_signals=inputs.sensor_signals[index],
        plasma_current_a=inputs.plasma_current_a[index],
    )


def _reference_for(inputs: EntrySolveInputs) -> ReferenceGeometry:
    """Describe a reference whose rows align to the subset's own solve clock."""

    times = np.asarray(_subset(inputs).time_s, dtype=float)
    count = times.size
    angle = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    lcfs = np.stack(
        [
            np.column_stack([1.04 + 0.31 * np.cos(angle), 0.41 * np.sin(angle)])
            for _ in range(count)
        ]
    )
    x_points = np.full((count, 2, 2), np.nan)
    x_points[:, 0, :] = (1.0, -0.42)
    return ReferenceGeometry(
        shot=REFERENCE_SHOT,
        time_s=times,
        magnetic_axis_m=np.tile((1.02, 0.01), (count, 1)),
        lcfs_m=lcfs,
        x_points_m=x_points,
        diverted=np.ones(count, dtype=bool),
        usable=np.ones(count, dtype=bool),
    )


def _relative_difference(left, right) -> float:
    """Return the largest relative disagreement, treating a NaN mismatch as infinite."""

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if np.isnan(left).any() != np.isnan(right).any():
        return float("inf")
    finite = np.isfinite(left) & np.isfinite(right)
    scale = np.maximum(np.abs(left[finite]), np.abs(right[finite]))
    difference = np.abs(left[finite] - right[finite])
    ratio = np.divide(difference, scale, out=difference.copy(), where=scale > 0.0)
    return float(np.max(ratio)) if ratio.size else 0.0


def _observations(score: ProductionShotScore) -> dict[str, object]:
    """Return every emitted quantity that is a function of the entry's payload."""

    result = score.result
    assert result is not None
    solve = result.chain.solve
    topology = result.chain.topology
    scorecard = result.chain.scorecard
    geometry = result.geometry_scores
    observations = {
        "flux": solve.flux,
        "residual": solve.residual,
        "trace": solve.trace,
        "magnetic_axis_m": topology.magnetic_axis_m,
        "lcfs_m": topology.lcfs_m,
        "x_point_m": topology.x_point_m,
        "diverted": topology.diverted,
        "core_mask": topology.core_mask,
        "common_scrape_off_mask": topology.common_scrape_off_mask,
        "private_flux_mask": topology.private_flux_mask,
        "excluded_material_mask": topology.excluded_material_mask,
        "seed_to_solved_lcfs_distance_m": (
            scorecard.geometry.seed_to_solved_lcfs_distance_m
        ),
        "profile_residual": scorecard.physics.profile_residual,
        "whitened_raw_magnetics_residual": (
            scorecard.physics.whitened_raw_magnetics_residual
        ),
        "fixed_point_defect": scorecard.physics.fixed_point_defect,
        "convergence_fraction": scorecard.solve_health.convergence_fraction,
        "confinement_fraction": scorecard.solve_health.confinement_fraction,
        "iteration_count": scorecard.solve_health.iteration_count,
        "temporal": scorecard.temporal.current_diffusion_flux_ledger_consistency,
        "reference_index": geometry.reference_index,
        "usable_reference": geometry.usable_reference,
        "magnetic_axis_distance_m": geometry.magnetic_axis_distance_m,
        "lcfs_distance_m": geometry.lcfs_distance_m,
        "x_point_distance_m": geometry.x_point_distance_m,
        "topology_class_agreement": geometry.topology_class_agreement,
    }
    for name, value in scorecard.registered_metrics.items():
        if name != ScorecardField.THROUGHPUT_SLICES_PER_CORE_S.value:
            observations[f"metric:{name}"] = np.asarray(float(value))
    for name, value in scorecard.verdicts.items():
        if name != ScorecardField.THROUGHPUT_SLICES_PER_CORE_S.value:
            observations[f"verdict:{name}"] = np.asarray(float(value))
    return observations


def _largest_difference(left: ProductionShotScore, right: ProductionShotScore) -> float:
    """Return the largest relative difference over every payload-derived output."""

    l_obs = _observations(left)
    r_obs = _observations(right)
    assert set(l_obs) == set(r_obs)
    return max(_relative_difference(l_obs[name], r_obs[name]) for name in l_obs)


@dataclass(frozen=True)
class _Seed:
    flux: np.ndarray
    ring: np.ndarray


class MomentSolver:
    """Provide one finite flux seed and ring boundary per slice."""

    config = SimpleNamespace(min_cells=5)

    def solve(self, measurement):
        level = float(measurement.plasma_current) / 1.0e5
        angle = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        return _Seed(
            flux=np.full(CELLS, level),
            ring=np.column_stack([1.0 + 0.3 * np.cos(angle), 0.4 * np.sin(angle)]),
        )


class ProfileSolver:
    """Small differentiable contraction with the production profile interface."""

    precision = Precision.DOUBLE

    def __init__(self, source_names, sensor_count):
        self.source_names = tuple(source_names)
        self.grid_r = np.linspace(1.0, 4.0, GRID)
        self.grid_z = np.linspace(-1.0, 2.0, GRID)
        self.cell_area = np.ones(CELLS)
        self.inside_limiter = np.ones((GRID, GRID), dtype=bool)
        self.source_to_grid = jnp.full((CELLS, len(self.source_names)), 1.0e-5)
        self.source_to_sensor = jnp.full((sensor_count, len(self.source_names)), 1.0e-6)
        self.plasma_to_sensor = jnp.full((sensor_count, CELLS), 2.0e-7)

    def least_squares_map(self, source, plasma, measured, scale, mask):
        del measured, scale, mask
        target = self.source_to_grid @ source + jnp.full(CELLS, plasma / 4.0e5)
        return lambda flux: 0.25 * flux + 0.75 * target

    def _profile_basis(self, flux):
        del flux
        return jnp.eye(CELLS), {}

    def _least_squares_coefficients(self, basis, source, plasma, measured, scale, mask):
        del basis, source, plasma, measured, scale, mask
        return jnp.full(CELLS, 1.0e-3)


def label_topology(flux):
    """Emit fixed-shape axis, null, boundary and four-domain labels."""

    count = flux.shape[0]
    angle = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    lcfs = np.stack(
        [
            np.column_stack([1.0 + 0.3 * np.cos(angle), 0.4 * np.sin(angle)])
            for _ in range(count)
        ]
    )
    core = np.ones((count, CELLS), dtype=bool)
    return TopologyLabels(
        magnetic_axis_m=np.column_stack([np.ones(count), np.zeros(count)]),
        x_point_m=np.column_stack([np.ones(count), -0.4 * np.ones(count)]),
        lcfs_m=lcfs,
        diverted=np.ones(count, dtype=bool),
        core_mask=core,
        common_scrape_off_mask=np.zeros_like(core),
        private_flux_mask=np.zeros_like(core),
        excluded_material_mask=np.zeros_like(core),
    )


def _components(inputs: EntrySolveInputs) -> SimpleNamespace:
    return SimpleNamespace(
        moment_solver=MomentSolver(),
        profile_solver=ProfileSolver(inputs.coil_channels, len(inputs.sensor_channels)),
        topology_labeler=label_topology,
        temporal_scorer=None,
    )


def _score(inputs: EntrySolveInputs, monkeypatch) -> ProductionShotScore:
    """Score one payload on the subset, holding the clock fixed."""

    monkeypatch.setattr(chain_module, "perf_counter", lambda: 0.0)
    return score_shot(
        REFERENCE_SHOT,
        inputs=_subset(inputs),
        components=_components(inputs),
        reference=_reference_for(inputs),
    )


@_needs_store
def test_the_entry_payload_carries_the_archive_quantities(entry_inputs, archive_inputs):
    """Every slice of every quantity both readers carry is identical."""

    assert entry_inputs.slice_count == archive_inputs.slice_count == 7500
    np.testing.assert_array_equal(entry_inputs.time_s, archive_inputs.time_s)
    np.testing.assert_array_equal(
        entry_inputs.coil_currents_a, archive_inputs.coil_currents_a
    )
    np.testing.assert_array_equal(
        entry_inputs.sensor_signals, archive_inputs.sensor_signals
    )
    np.testing.assert_array_equal(
        entry_inputs.plasma_current_a, archive_inputs.plasma_current_a
    )
    assert entry_inputs.sensor_units == archive_inputs.sensor_units


@_needs_store
def test_the_gate_names_exactly_the_absent_quantities(entry_inputs):
    """The payload names the two p6 columns and the correction ladder, and no more."""

    assert set(entry_inputs.absent) == {
        "p6_lower",
        "p6_upper",
        ABSENT_CANDIDATE_SETTINGS,
    }


@_needs_store
def test_the_entry_scores_identically_to_the_archive_projection(
    served, entry_inputs, archive_inputs, monkeypatch
):
    """The chain's outputs on the entry equal the archive's on the same quantity."""

    entry_result = _score(entry_inputs, monkeypatch)
    archive_result = _score(archive_inputs, monkeypatch)
    difference = _largest_difference(entry_result, archive_result)

    assert difference <= RELATIVE_TOLERANCE, f"largest relative difference {difference}"
    assert entry_result.absent == entry_inputs.absent
    assert entry_result.result is not None
    assert entry_result.result.chain.solve.slice_count == len(SUBSET)


@_needs_store
def test_a_perturbed_coil_current_changes_the_scores(
    tmp_path, entry_inputs, monkeypatch
):
    """A current edited in the written entry moves the payload and fails the comparison.

    This is the control the equality above rests on: a wrong current reaches the
    payload the chain scores, so the agreement is a fact about this reader
    rather than about two runs of one computation.
    """

    family = entry_inputs.coil_channels[0]
    perturbed_entry, _, _ = _serve(tmp_path, perturb_current_family=family)
    perturbed = read_parity_chain_inputs(perturbed_entry, shot=REFERENCE_SHOT)

    changed = np.abs(
        perturbed.coil_currents_a[:, perturbed.coil_channels.index(family)]
        - entry_inputs.coil_currents_a[:, entry_inputs.coil_channels.index(family)]
    )
    assert np.max(changed) == pytest.approx(1.0, rel=0.0, abs=1.0e-9)

    baseline = _score(entry_inputs, monkeypatch)
    controlled = _score(perturbed, monkeypatch)
    difference = _largest_difference(baseline, controlled)
    assert difference > RELATIVE_TOLERANCE, (
        f"a perturbed current left every output within {difference}, so the "
        "equality comparison cannot fail"
    )


@_needs_store
def test_a_perturbed_turn_count_does_not_reach_the_gate(
    tmp_path, entry_inputs, monkeypatch
):
    """A turn count is not a quantity this reader consumes, so it changes nothing.

    The parity chain reads coil currents and sensor samples in SI units; it
    never forms an ampere-turn weight.  The control above perturbs a current for
    exactly this reason.
    """

    family = entry_inputs.coil_channels[0]
    perturbed_entry, _, _ = _serve(tmp_path, perturb_family=family)
    perturbed = read_parity_chain_inputs(perturbed_entry, shot=REFERENCE_SHOT)

    np.testing.assert_array_equal(
        perturbed.coil_currents_a, entry_inputs.coil_currents_a
    )
    np.testing.assert_array_equal(perturbed.sensor_signals, entry_inputs.sensor_signals)
    np.testing.assert_array_equal(
        perturbed.plasma_current_a, entry_inputs.plasma_current_a
    )

    assert (
        _largest_difference(
            _score(entry_inputs, monkeypatch), _score(perturbed, monkeypatch)
        )
        == 0.0
    )


@_needs_store
def test_an_entry_without_the_optional_quantities_still_completes(
    tmp_path, monkeypatch
):
    """Strip the optional records: the reader and the chain complete, naming each."""

    import nova_ingest.mast_solve_input_ids as authoring

    for name in (
        "write_dispositions",
        "write_acquisition_scales",
        "write_sources",
    ):
        monkeypatch.setattr(authoring, name, lambda *args, **kwargs: None)
    reopened, _, _ = _serve(tmp_path)
    inputs = read_parity_chain_inputs(reopened, shot=REFERENCE_SHOT)

    for name in (
        ABSENT_DISPOSITIONS,
        ABSENT_CHANNEL_IDENTITY,
        ABSENT_SOURCE_PROVENANCE,
        ABSENT_CANDIDATE_SETTINGS,
        "p6_lower",
        "p6_upper",
    ):
        assert name in inputs.absent, name
    assert inputs.corrections == ()
    assert inputs.provenance == ()

    result = _score(inputs, monkeypatch)
    assert result.result is not None
    assert result.result.chain.solve.slice_count == len(SUBSET)
    assert result.skipped_slices == ()
    assert set(inputs.absent) <= set(result.absent)
