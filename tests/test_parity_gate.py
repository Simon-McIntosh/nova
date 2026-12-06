"""Frozen-cohort banking preserves per-slice verdicts and coverage causes."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import nova.imas.parity_chain as chain_module
import nova.imas.parity_gate as gate_module
from nova.equilibrium.moment import UnsupportedSlice
from nova.imas.entry_solve_inputs import EntrySolveInputs
from nova.imas.mast_efit_referee import FROZEN_SHOTS
from nova.imas.parity_gate import (
    ScoredSlice,
    SlicePartitionReport,
    ProductionShotScore,
    SkippedSlice,
    aggregate_frozen_shot_reports,
    aggregate_scorecard_partitions,
    bank_frozen_scorecard,
    print_frozen_gate_report,
    score_shot,
)
from nova.imas.reference_parity import ReferenceGeometry
from nova.imas.parity_tolerances import (
    SCORECARD_FIELDS,
    MagneticsBudgetClass,
    ScorecardField,
)


def _scored_result(shot: int, *, missing_reference: bool = True):
    count = 3
    time = np.array([0.10, 0.11, 0.12])
    usable = np.array([True, not missing_reference, True])
    reference_index = np.array([0, -1 if missing_reference else 1, 2])
    geometry = SimpleNamespace(
        usable_reference=usable,
        reference_index=reference_index,
        reference_time_s=np.where(usable, time, np.nan),
        magnetic_axis_distance_m=np.array([0.0001, 0.0002, 0.0003]),
        lcfs_distance_m=np.array([0.0001, 0.0002, 0.0003]),
        x_point_distance_m=np.array([0.001, 0.002, np.nan]),
        topology_class_agreement=np.ones(count),
    )
    scorecard = SimpleNamespace(
        shot=shot,
        time_s=time,
        slice_count=count,
        magnetics_budget=MagneticsBudgetClass.SOURCE_CUTOVER,
        physics=SimpleNamespace(
            profile_residual=np.array([0.02, 0.03, 0.04]),
            fixed_point_defect=np.full(count, 1.0e-10),
            whitened_raw_magnetics_residual=np.full(count, 0.1),
        ),
        solve_health=SimpleNamespace(
            iteration_count=np.full(count, 8),
            throughput_slices_per_second=np.ones(count),
        ),
        temporal=SimpleNamespace(
            current_diffusion_flux_ledger_consistency=np.full(count, 0.001)
        ),
    )
    chain = SimpleNamespace(
        scorecard=scorecard,
        solve=SimpleNamespace(
            residual=np.full(count, 1.0e-10),
            flux=np.arange(count * 4, dtype=float).reshape(count, 4),
        ),
        topology=SimpleNamespace(core_mask=np.ones((count, 2), dtype=bool)),
    )
    return SimpleNamespace(scorecard=scorecard, geometry_scores=geometry, chain=chain)


def test_bank_covers_all_six_shots_and_all_registered_fields(tmp_path):
    artifact = tmp_path / "scorecard.json"
    figures = tmp_path / "figures"

    report = bank_frozen_scorecard(
        _scored_result,
        shots=FROZEN_SHOTS,
        artifact_path=artifact,
        figure_dir=figures,
    )

    assert report.completed_shots == FROZEN_SHOTS
    assert report.incomplete_shots == ()
    assert report.not_attempted_shots == ()
    assert report.status == "fail"
    assert len(report.scored_slices) == 12
    assert len(report.skipped_slices) == 6
    for row in report.scored_slices:
        assert set(row.metrics) == SCORECARD_FIELDS
        assert set(row.verdicts) == SCORECARD_FIELDS
    for summary in report.shot_summaries:
        assert summary.available_slices == 3
        assert summary.scored_slices == 2
        assert summary.skipped_slices == 1
        assert summary.skip_causes == {"no-reference-within-time-tolerance": 1}
        assert set(summary.pass_fraction_by_metric) == SCORECARD_FIELDS
        assert (
            summary.pass_fraction_by_metric[ScorecardField.X_POINT_DISTANCE_M.value]
            == 0.5
        )

    banked = json.loads(artifact.read_text())
    assert banked["requested_shots"] == list(FROZEN_SHOTS)
    assert banked["incomplete_shots"] == []
    assert len(banked["scored_slices"]) == 12
    assert set(banked["pass_fraction_by_metric"]) == SCORECARD_FIELDS
    assert banked["scored_slices"][-1]["metrics"]["x_point_distance_m"] is None
    assert {path.name for path in figures.iterdir()} == {
        "boundary-distance-distributions.svg",
        "flux-map-overlays.svg",
        "residual-decomposition.svg",
    }
    assert report.figures == (
        "/nova/figures/spine-efit-parity/flux-map-overlays.svg",
        "/nova/figures/spine-efit-parity/boundary-distance-distributions.svg",
        "/nova/figures/spine-efit-parity/residual-decomposition.svg",
    )


def test_nonfinite_metric_is_a_scored_failure_not_a_skip(tmp_path):
    report = bank_frozen_scorecard(
        lambda shot: _scored_result(shot, missing_reference=False),
        shots=(21978,),
        artifact_path=tmp_path / "scorecard.json",
        figure_dir=tmp_path / "figures",
    )

    assert report.shot_summaries[0].scored_slices == 3
    assert report.shot_summaries[0].skipped_slices == 0
    failed = report.scored_slices[-1]
    assert np.isnan(failed.metrics[ScorecardField.X_POINT_DISTANCE_M.value])
    assert not failed.verdicts[ScorecardField.X_POINT_DISTANCE_M.value]


def test_profile_reproduction_and_fixed_point_defect_remain_distinct():
    result = _scored_result(21978, missing_reference=False)
    result.chain.solve.residual[:] = [0.003, 0.004, 0.005]

    metrics = gate_module._slice_metrics(result, 0)

    assert metrics[ScorecardField.PROFILE_RESIDUAL_RMS.value] == pytest.approx(0.02)
    assert metrics[ScorecardField.FIXED_POINT_DEFECT.value] == pytest.approx(0.003)
    assert metrics[ScorecardField.MAGNETICS_RESIDUAL_WHITENED_RMS.value] == 0.1
    assert (
        metrics[ScorecardField.PROFILE_RESIDUAL_RMS.value]
        != metrics[ScorecardField.FIXED_POINT_DEFECT.value]
    )


def test_unsupported_first_slice_is_skipped_and_later_slices_are_scored(tmp_path):
    def scorer(shot):
        result = _scored_result(shot, missing_reference=False)
        return ProductionShotScore(
            shot=shot,
            available_slices=4,
            source_slice_indices=(1, 2, 3),
            result=result,
            skipped_slices=(
                SkippedSlice(
                    shot=shot,
                    slice_index=0,
                    time_s=0.09,
                    cause="seed-disc-insufficient-supported-cells",
                    details={
                        "supported_cell_count": 4,
                        "minimum_cell_count": 5,
                    },
                ),
            ),
            magnetics_budget=MagneticsBudgetClass.SOURCE_CUTOVER,
            min_cells=5,
        )

    report = bank_frozen_scorecard(
        scorer,
        shots=(21978,),
        artifact_path=tmp_path / "scorecard.json",
        figure_dir=tmp_path / "figures",
    )

    assert report.completed_shots == (21978,)
    assert [row.slice_index for row in report.scored_slices] == [1, 2, 3]
    assert report.skipped_slices[0].slice_index == 0
    assert report.shot_summaries[0].available_slices == 4
    assert report.shot_summaries[0].scored_slices == 3
    assert report.shot_summaries[0].skip_causes == {
        "seed-disc-insufficient-supported-cells": 1
    }
    assert report.skipped_slices[0].details == {
        "supported_cell_count": 4,
        "minimum_cell_count": 5,
    }


def test_seed_screening_catches_only_typed_unsupported_slices():
    inputs = EntrySolveInputs(
        shot=21978,
        time_s=np.array([0.1, 0.2]),
        coil_channels=("coil",),
        coil_currents_a=np.ones((2, 1)),
        sensor_channels=("sensor",),
        sensor_signals=np.array([[1.0], [2.0]]),
        sensor_units=("T",),
        plasma_current_a=np.ones(2),
    )
    profile = SimpleNamespace(
        source_names=("coil",),
        source_to_sensor=np.ones((1, 1)),
        source_to_grid=np.ones((4, 1)),
    )

    class MomentSolver:
        calls = 0

        def solve(self, _measurement):
            self.calls += 1
            if self.calls == 1:
                raise UnsupportedSlice(
                    "seed-disc-insufficient-supported-cells",
                    supported_cell_count=4,
                    minimum_cell_count=5,
                )
            return SimpleNamespace(flux=np.zeros(4))

    indices, seeds, refused, _scale = chain_module.moment_seed_support(
        MomentSolver(), profile, inputs
    )

    assert indices == (1,)
    assert len(seeds) == 1
    assert refused == (
        (
            0,
            "seed-disc-insufficient-supported-cells",
            {"supported_cell_count": 4, "minimum_cell_count": 5},
        ),
    )

    class BrokenMomentSolver:
        def solve(self, _measurement):
            raise ValueError("linear algebra defect")

    with pytest.raises(ValueError, match="linear algebra defect"):
        chain_module.moment_seed_support(BrokenMomentSolver(), profile, inputs)


def _partition_report(start, stop, *, shot=21978, scored_indices=()):
    scored_set = set(scored_indices)
    metrics = {field: 0.0 for field in SCORECARD_FIELDS}
    verdicts = {field: False for field in SCORECARD_FIELDS}
    return SlicePartitionReport(
        generated_at="2026-08-13T00:00:00+00:00",
        shot=shot,
        available_slices=4,
        slice_start=start,
        slice_stop=stop,
        min_cells=5,
        magnetics_budget=str(MagneticsBudgetClass.SOURCE_CUTOVER),
        scored_slices=tuple(
            ScoredSlice(
                shot=shot,
                slice_index=index,
                time_s=0.01 * index,
                reference_time_s=0.01 * index,
                metrics=metrics,
                verdicts=verdicts,
            )
            for index in range(start, stop)
            if index in scored_set
        ),
        skipped_slices=tuple(
            SkippedSlice(
                shot=shot,
                slice_index=index,
                time_s=0.01 * index,
                cause="seed-disc-insufficient-supported-cells",
            )
            for index in range(start, stop)
            if index not in scored_set
        ),
    )


def test_partition_aggregation_requires_exact_coverage_and_banks_boundaries(tmp_path):
    first = tmp_path / "partition-0.json"
    second = tmp_path / "partition-1.json"
    artifact = tmp_path / "scorecard.json"
    gate_module._bank_report(_partition_report(0, 2, scored_indices=(1,)), first)
    gate_module._bank_report(_partition_report(2, 4, scored_indices=(2, 3)), second)

    report = aggregate_scorecard_partitions((first, second), artifact_path=artifact)

    assert report.completed_shots == (21978,)
    assert report.shot_summaries[0].available_slices == 4
    assert report.shot_summaries[0].scored_slices == 3
    assert report.shot_summaries[0].skipped_slices == 1
    assert [row.slice_index for row in report.scored_slices] == [1, 2, 3]
    assert [(row.slice_start, row.slice_stop) for row in report.partitions] == [
        (0, 2),
        (2, 4),
    ]
    assert report.min_cells == 5
    banked = json.loads(artifact.read_text())
    assert banked["partitions"][0]["artifact"] == str(first.resolve())
    assert banked["min_cells"] == 5
    assert not artifact.with_suffix(".json.tmp").exists()


def test_partition_aggregation_rejects_a_coverage_gap(tmp_path):
    first = tmp_path / "partition-0.json"
    second = tmp_path / "partition-1.json"
    gate_module._bank_report(_partition_report(0, 1), first)
    gate_module._bank_report(_partition_report(2, 4), second)

    with pytest.raises(ValueError, match="expected slice 1, found 2"):
        aggregate_scorecard_partitions(
            (first, second), artifact_path=tmp_path / "scorecard.json"
        )


def _bank_test_shot_report(tmp_path, shot):
    partition_paths = []
    for start, stop in ((0, 2), (2, 4)):
        path = tmp_path / f"partition-{shot}-{start}.json"
        gate_module._bank_report(
            _partition_report(
                start,
                stop,
                shot=shot,
                scored_indices=tuple(range(start, stop)),
            ),
            path,
        )
        partition_paths.append(path)
    report_path = tmp_path / f"shot-{shot}.json"
    aggregate_scorecard_partitions(
        tuple(partition_paths), artifact_path=report_path, shot=shot
    )
    return report_path


def test_frozen_cohort_aggregation_banks_each_shot_and_metric_verdict(tmp_path):
    first = _bank_test_shot_report(tmp_path, 21978)
    second = _bank_test_shot_report(tmp_path, 21983)
    artifact = tmp_path / "cohort.json"

    report = aggregate_frozen_shot_reports(
        (first, second), artifact_path=artifact, shots=(21978, 21983)
    )

    assert report.completed_shots == (21978, 21983)
    assert report.not_attempted_shots == ()
    assert report.status == "fail"
    assert len(report.scored_slices) == 8
    assert len(report.partitions) == 4
    assert {partition.shot for partition in report.partitions} == {21978, 21983}
    assert set(report.verdict_by_metric) == SCORECARD_FIELDS
    assert all(not verdict for verdict in report.verdict_by_metric.values())
    for summary in report.shot_summaries:
        assert summary.available_slices == 4
        assert summary.scored_slices == 4
        assert summary.skipped_slices == 0
        assert set(summary.verdict_by_metric) == SCORECARD_FIELDS
    banked = json.loads(artifact.read_text())
    assert banked["requested_shots"] == [21978, 21983]
    assert banked["min_cells"] == 5


def test_frozen_cohort_names_unbanked_shots_not_attempted(tmp_path):
    first = _bank_test_shot_report(tmp_path, 21978)

    report = aggregate_frozen_shot_reports(
        (first,),
        artifact_path=tmp_path / "partial.json",
        shots=(21978, 21983),
    )

    assert report.status == "incomplete"
    assert report.completed_shots == (21978,)
    assert report.incomplete_shots == (21983,)
    assert report.not_attempted_shots == (21983,)


def test_nonfinite_trace_is_retained_as_zero_convergence():
    trace = np.array([[np.nan, np.nan], [4.0, 2.0]])
    final = np.array([np.nan, 1.0])

    fraction = chain_module._convergence_fraction(trace, final)

    np.testing.assert_allclose(fraction, [0.0, 0.75])


def test_completed_chain_with_no_reference_rows_remains_available_for_skipping(
    monkeypatch,
):
    geometry = SimpleNamespace(usable_slice_count=0)
    chain = SimpleNamespace(
        scorecard=SimpleNamespace(time_s=np.array([0.1])), topology=object()
    )
    referee = object()
    monkeypatch.setattr(gate_module, "compare_reference_geometry", lambda *_a: geometry)
    monkeypatch.setattr(
        gate_module,
        "score_against_reference",
        lambda *_a, **_k: pytest.fail("empty reference comparison must not be reduced"),
    )

    result = gate_module._score_completed_chain(chain, referee)

    assert result.chain is chain
    assert result.referee is referee
    assert result.geometry_scores is geometry


def test_failed_shot_is_named_while_remaining_shots_continue(tmp_path):
    def scorer(shot):
        if shot == 21986:
            raise FileNotFoundError("referee catalogue unavailable")
        return _scored_result(shot)

    report = bank_frozen_scorecard(
        scorer,
        shots=FROZEN_SHOTS,
        artifact_path=tmp_path / "scorecard.json",
        figure_dir=tmp_path / "figures",
    )

    assert report.status == "incomplete"
    assert report.incomplete_shots == (21986,)
    assert set(report.completed_shots) == set(FROZEN_SHOTS) - {21986}
    assert report.run_errors == {
        21986: "FileNotFoundError: referee catalogue unavailable"
    }


def test_shot_budget_names_unattempted_remainder_and_prints_overall_fractions(
    tmp_path, capsys
):
    report = bank_frozen_scorecard(
        _scored_result,
        shots=FROZEN_SHOTS,
        artifact_path=tmp_path / "scorecard.json",
        figure_dir=tmp_path / "figures",
        max_shots=2,
    )

    print_frozen_gate_report(report)
    output = capsys.readouterr().out

    assert report.completed_shots == FROZEN_SHOTS[:2]
    assert report.not_attempted_shots == FROZEN_SHOTS[2:]
    assert report.incomplete_shots == FROZEN_SHOTS[2:]
    assert "not_attempted_shots: [21985, 21986, 21989, 22086]" in output
    assert "overall_pass_fraction_by_metric:" in output
    for field in SCORECARD_FIELDS:
        assert f"  {field}:" in output


def _reference_record() -> ReferenceGeometry:
    """Return a one-row reference aligned to a cut-down solve clock."""

    return ReferenceGeometry(
        shot=21978,
        time_s=np.array([0.0]),
        magnetic_axis_m=np.array([[1.5, 0.0]]),
        lcfs_m=np.array([[[1.0, 0.0], [1.0, 1.0], [1.0, 0.0]]]),
        x_points_m=np.zeros((1, 2, 2)),
        diverted=np.zeros(1, dtype=bool),
        usable=np.ones(1, dtype=bool),
    )


def _three_slice_inputs() -> EntrySolveInputs:
    return EntrySolveInputs(
        shot=21978,
        time_s=np.array([0.1, 0.2, 0.3]),
        coil_channels=("coil",),
        coil_currents_a=np.ones((3, 1)),
        sensor_channels=("sensor",),
        sensor_signals=np.array([[1.0], [3.0], [101.0]]),
        sensor_units=("T",),
        plasma_current_a=np.ones(3),
        absent=("p6_lower", "p6_upper"),
    )


def test_score_shot_scores_with_the_supplied_components_and_reference(monkeypatch):
    components = SimpleNamespace(
        moment_solver=SimpleNamespace(config=SimpleNamespace(min_cells=5)),
        profile_solver=SimpleNamespace(source_names=("coil",)),
        topology_labeler=object(),
        temporal_scorer=object(),
    )
    inputs = _three_slice_inputs()
    reference = _reference_record()
    calls = []

    def support(moment_solver, profile_solver, received, **arguments):
        calls.append(("support", moment_solver, profile_solver, received, arguments))
        return (1, 2), (object(), object()), (), np.ones(1)

    chain = SimpleNamespace(absent=("p6_lower", "p6_upper"))
    expected = object()

    def score(received, **arguments):
        calls.append(("score", received, arguments))
        return chain

    monkeypatch.setattr(gate_module, "moment_seed_support", support)
    monkeypatch.setattr(gate_module, "score_parity_chain", score)
    monkeypatch.setattr(
        gate_module,
        "_score_completed_chain",
        lambda received_chain, received_reference: (
            expected
            if (received_chain, received_reference) == (chain, reference)
            else None
        ),
    )

    result = score_shot(
        21978, inputs=inputs, components=components, reference=reference
    )

    assert result.result is expected
    assert result.source_slice_indices == (1, 2)
    assert result.available_slices == 3
    assert result.absent == ("p6_lower", "p6_upper")
    assert result.min_cells == 5
    assert calls[0][0] == "support"
    assert calls[0][4]["sensor_scale"] == pytest.approx(
        gate_module.sensor_scales(inputs.sensor_signals, None)
    )
    assert calls[1][1].time_s.tolist() == [0.2, 0.3]
    assert calls[1][2] == {
        "moment_solver": components.moment_solver,
        "profile_solver": components.profile_solver,
        "topology_labeler": components.topology_labeler,
        "temporal_scorer": components.temporal_scorer,
        "sensor_scale": calls[1][2]["sensor_scale"],
        "magnetics_budget": MagneticsBudgetClass.SOURCE_CUTOVER,
    }


def test_score_shot_holds_the_full_shot_sensor_scale_over_a_slice_interval(
    monkeypatch,
):
    components = SimpleNamespace(
        moment_solver=SimpleNamespace(config=SimpleNamespace(min_cells=5)),
        profile_solver=SimpleNamespace(source_names=("coil",)),
        topology_labeler=object(),
        temporal_scorer=object(),
    )
    inputs = _three_slice_inputs()
    observed = {}

    def support(_moment, _profile, selected, **arguments):
        observed["selected"] = selected
        observed["scale"] = arguments["sensor_scale"]
        return (), (), (), arguments["sensor_scale"]

    monkeypatch.setattr(gate_module, "moment_seed_support", support)

    result = score_shot(
        21978,
        inputs=inputs,
        components=components,
        reference=_reference_record(),
        slice_start=1,
        slice_stop=2,
    )

    expected_full_shot = gate_module.sensor_scales(inputs.sensor_signals, None)
    selected_local = gate_module.sensor_scales(
        observed["selected"].sensor_signals, None
    )
    np.testing.assert_allclose(observed["scale"], expected_full_shot)
    assert not np.allclose(observed["scale"], selected_local)
    assert observed["selected"].time_s.tolist() == [0.2]
    assert result.result is None
    assert result.absent == ("p6_lower", "p6_upper")


def test_score_shot_names_every_refused_slice_with_its_condition(monkeypatch):
    components = SimpleNamespace(
        moment_solver=SimpleNamespace(config=SimpleNamespace(min_cells=3)),
        profile_solver=SimpleNamespace(source_names=("coil",)),
        topology_labeler=object(),
        temporal_scorer=object(),
    )
    monkeypatch.setattr(
        gate_module,
        "moment_seed_support",
        lambda *_a, **_k: (
            (2,),
            (object(),),
            ((1, "seed-disc-insufficient-supported-cells", {"cells": 2}),),
            np.ones(1),
        ),
    )
    chain = SimpleNamespace(absent=("p6_lower", "p6_upper"))
    monkeypatch.setattr(gate_module, "score_parity_chain", lambda *_a, **_k: chain)
    monkeypatch.setattr(
        gate_module, "_score_completed_chain", lambda *_a, **_k: object()
    )

    result = score_shot(
        21978,
        inputs=_three_slice_inputs(),
        components=components,
        reference=_reference_record(),
    )

    assert result.source_slice_indices == (2,)
    assert result.skipped_slices[0].slice_index == 1
    assert result.skipped_slices[0].time_s == pytest.approx(0.2)
    assert result.skipped_slices[0].cause == "seed-disc-insufficient-supported-cells"
    assert result.skipped_slices[0].details == {"cells": 2}


def test_the_gate_imports_only_the_generic_reader_set() -> None:
    """The gate reaches no machine-named module the ingest member owns."""

    import ast
    from pathlib import Path

    tree = ast.parse(Path(gate_module.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)

    assert {name for name in imported if name.startswith("nova.imas.")} == {
        "nova.imas.entry_solve_inputs",
        "nova.imas.parity_chain",
        "nova.imas.parity_tolerances",
        "nova.imas.reference_parity",
    }
