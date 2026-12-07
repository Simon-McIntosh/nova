"""The corrected solve inputs a served entry carries, read without a machine name.

The three MAST analysis modules consume one dense payload; these tests hold the
generic entry reader to it.  On the reference shot's entry the reader's arrays
must be the payload's own, and the optional quantities the entry does not carry
must be named rather than read as zeros.  A perturbed written sample is the
control: the comparison fails, so the equality above is not vacuous.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from imas.ids_defs import EMPTY_FLOAT

from nova_ingest.mast_catalog_geometry import MachineGeometryRegistry
from nova.imas.channel_drive import TURN_UNCERTAINTY
from nova.imas.entry_solve_inputs import (
    ABSENT_CANDIDATE_SETTINGS,
    ABSENT_CHANNEL_IDENTITY,
    ABSENT_DISPOSITION_PREFIX,
    ABSENT_DISPOSITIONS,
    ABSENT_SOURCE_PROVENANCE,
    ABSENT_TURN_UNCERTAINTY,
    read_corrected_solve_inputs_from_entry,
)
from nova.imas.reconstruction_loop import RECONSTRUCTION_OCCURRENCE
from nova_ingest.mast_description import REPRESENTATIVE_SHOT, publish_refined_artifact
from nova_ingest.mast_solve_input_ids import (
    build_solve_input_map,
    fill_solve_inputs,
    open_verified_description,
    write_and_reopen,
)
from nova.imas.solve_inputs import (
    SHOT_STORE,
    read_corrected_solve_inputs,
    read_solve_inputs,
)

REFERENCE_SHOT_NAME = "reference"
REFERENCE_SHOT = 21978

_needs_store = pytest.mark.skipif(
    not Path(SHOT_STORE).is_dir(), reason=f"no MAST store at {SHOT_STORE}"
)


def _serve(reference: Path):
    """Fill the reference shot into a fresh description and reopen what it wrote."""

    artifact = publish_refined_artifact(reference / "refined")
    description = open_verified_description(artifact)
    registry = MachineGeometryRegistry.default().select(REPRESENTATIVE_SHOT)
    families = registry.configuration.geometry["magnetics"]["poloidal_probes"]
    source_map = build_solve_input_map(description, families, shot=REFERENCE_SHOT)
    signals = read_solve_inputs(source_map, REFERENCE_SHOT)
    fill = fill_solve_inputs(description.ids, signals, signals.source_map)
    assert fill.reconstruction is not None
    return write_and_reopen(
        description.ids,
        reference / "served",
        dd_version=description.dd_version,
        extra_occurrences=(
            ("magnetics", RECONSTRUCTION_OCCURRENCE, fill.reconstruction),
        ),
    )


@pytest.fixture(scope="module")
def served_shot(tmp_path_factory):
    """Return the reference shot's entry and the corrected payload it should carry."""

    reopened = _serve(tmp_path_factory.mktemp("served_full"))
    return reopened, read_corrected_solve_inputs(REFERENCE_SHOT)


def _column(payload, name: str) -> np.ndarray:
    return payload.coil_currents_a[:, payload.coil_channels.index(name)]


@_needs_store
def test_the_reader_reproduces_the_corrected_payload(served_shot):
    """Every array the payload carries is the entry's own, bit for bit."""

    reopened, payload = served_shot
    inputs = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)

    assert np.array_equal(inputs.time_s, payload.time_s)

    carried = set(payload.coil_channels) - {"p6_lower", "p6_upper"}
    assert set(inputs.coil_channels) == carried
    for name in inputs.coil_channels:
        column = inputs.coil_currents_a[:, inputs.coil_channels.index(name)]
        assert np.array_equal(column, _column(payload, name)), name

    columns = [
        payload.sensor_channels.index(channel) for channel in inputs.sensor_channels
    ]
    assert set(inputs.sensor_channels) == set(payload.sensor_channels) - {"fl_p6u_1"}
    assert np.array_equal(inputs.sensor_signals, payload.sensor_signals[:, columns])
    assert inputs.sensor_units == tuple(
        payload.sensor_units[index] for index in columns
    )
    assert np.array_equal(inputs.plasma_current_a, payload.plasma_current_a)


@_needs_store
def test_the_reader_names_the_two_columns_the_source_cannot_provide(served_shot):
    """Both p6 columns are absent by name, and the reason travels with them."""

    reopened, _ = served_shot
    inputs = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)
    assert {"p6_lower", "p6_upper"} <= set(inputs.absent)
    for name in ("p6_lower", "p6_upper"):
        assert "turn count unset" in inputs.absent_reasons[name]
        assert name not in inputs.coil_channels


@_needs_store
def test_the_reader_marks_the_correction_ladder_absent(served_shot):
    """The candidate settings behind each correction have no dictionary field."""

    reopened, payload = served_shot
    inputs = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)
    assert ABSENT_CANDIDATE_SETTINGS in inputs.absent
    assert [row.channel for row in inputs.corrections] == list(inputs.sensor_channels)
    corrections = {row.channel: row for row in payload.corrections}
    for restored in inputs.corrections:
        reference = corrections[restored.channel]
        assert restored.shot == reference.shot
        assert restored.scale == reference.scale
        assert restored.disposition == reference.disposition


@_needs_store
def test_an_entry_without_the_optional_quantities_still_completes(
    tmp_path, monkeypatch
):
    """Strip the optional records: the reader completes and names every one."""

    import nova_ingest.mast_solve_input_ids as authoring

    for name in (
        "write_dispositions",
        "write_acquisition_scales",
        "write_sources",
        "write_channel_validity",
    ):
        monkeypatch.setattr(authoring, name, lambda *args, **kwargs: None)
    reopened = _serve(tmp_path)
    inputs = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)

    assert inputs.slice_count > 0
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


@_needs_store
def test_the_turn_interval_quantity_is_the_drive_maps_own_name(tmp_path):
    """The entry's absent name is the drive map's, and it tracks the intervals.

    The reference authoring writes an interval beside every turn count, so the
    quantity is not named.  Removing the bounds leaves counts with no interval,
    which the entry must name under the same constant the drive map uses rather
    than read as a zero-width agreement.
    """

    reopened = _serve(tmp_path)
    inputs = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)

    assert ABSENT_TURN_UNCERTAINTY == TURN_UNCERTAINTY
    assert ABSENT_TURN_UNCERTAINTY not in inputs.absent

    for coil in reopened["pf_active"].coil:
        for element in coil.element:
            element.turns_with_sign_error_upper = EMPTY_FLOAT
            element.turns_with_sign_error_lower = EMPTY_FLOAT
    stripped = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)
    assert ABSENT_TURN_UNCERTAINTY in stripped.absent


@_needs_store
def test_a_sensor_without_a_recorded_disposition_is_named(tmp_path, monkeypatch):
    """A partial disposition record names the channels it did not reach.

    Dropping such a channel from the correction list silently would read as a
    channel that needed no correction, so the reader names each one instead.
    """

    import nova_ingest.mast_solve_input_ids as authoring
    import nova.imas.entry_quantities as quantities

    original = quantities.write_dispositions
    written: list[str] = []

    def half(ids, *, path, dispositions, nodes=None):
        ordered = sorted(dispositions.items())
        kept = dict(ordered[: len(ordered) // 2])
        written.extend(kept)
        original(
            ids,
            path=path,
            dispositions=kept,
            nodes=None
            if nodes is None
            else {k: v for k, v in nodes.items() if k in kept},
        )

    monkeypatch.setattr(authoring, "write_dispositions", half)
    reopened = _serve(tmp_path)
    inputs = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)

    recorded = set(written)
    channels = set(inputs.sensor_channels)
    assert recorded
    assert {row.channel for row in inputs.corrections} == recorded & channels
    unrecorded = channels - recorded
    assert unrecorded
    for channel in unrecorded:
        assert ABSENT_DISPOSITION_PREFIX + channel in inputs.absent


@_needs_store
def test_a_perturbed_written_sample_fails_the_payload_comparison(served_shot):
    """Move one written sample: the equality this suite rests on must break."""

    reopened, payload = served_shot
    floor = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)
    magnetics = reopened["magnetics"]
    data = np.array(np.asarray(magnetics.ip[0].data), dtype=float)
    value = float(data[500])
    data[500] = value + 1.0
    magnetics.ip[0].data = data

    altered = read_corrected_solve_inputs_from_entry(reopened, shot=REFERENCE_SHOT)
    assert np.array_equal(floor.plasma_current_a, payload.plasma_current_a)
    assert not np.array_equal(altered.plasma_current_a, payload.plasma_current_a)
    assert altered.plasma_current_a[500] == pytest.approx(value + 1.0)
