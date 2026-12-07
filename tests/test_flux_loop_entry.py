"""The flux-loop check reads its description and solve inputs from the entry.

The check consumes a machine description, the turns each conductor carries and
the reconstruction's own loop table.  These tests hold its entry reader to the
archive figures the check was validated against: on the reference shot's entry
the positions and ampere-turn weights must be the archive's own, the optional
quantities the entry lacks must be named rather than read as zeros, and an
entry stripped of the optional records must still complete.  A perturbed turn
count is the control: the weight comparison fails, so the equality above is
not vacuous.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nova_ingest.mast_catalog_geometry import MachineGeometryRegistry
from nova.imas.dataset import open_db_entry
from nova.imas.channel_drive import DERIVED_TURN_CHANNELS, channel_drives
from nova.imas.entry_quantities import read_coil_turns
from nova.imas.entry_solve_inputs import (
    ABSENT_CANDIDATE_SETTINGS,
    ABSENT_CHANNEL_IDENTITY,
    ABSENT_DISPOSITIONS,
    ABSENT_SOURCE_PROVENANCE,
)
from nova.imas.flux_loop_adjudication import (
    ABSENT_RECONSTRUCTION_LOOP_TABLE,
    FluxLoopInputs,
    described_loop_positions,
    read_flux_loop_inputs,
)
from nova.imas.machine_drive import DriveMap
from nova.imas.reconstruction_loop import RECONSTRUCTION_OCCURRENCE
from nova_ingest.mast_description import REPRESENTATIVE_SHOT, publish_refined_artifact
from nova_ingest.mast_solve_input_ids import (
    build_solve_input_map,
    fill_solve_inputs,
    open_verified_description,
)
from nova.imas.solve_inputs import (
    SHOT_STORE,
    read_solve_inputs,
    reconstruction_loop_positions,
)

REFERENCE_SHOT = 21978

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


def _serve(reference: Path, *, perturb_family: str | None = None):
    """Fill the reference shot into a fresh description and reopen what it wrote.

    ``perturb_family`` moves one coil set's stated turn count by one before the
    entry is written, which is the control on the weight the check reads.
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

    return _serve(tmp_path_factory.mktemp("flux_loop_entry"))


@pytest.fixture(scope="module")
def entry_inputs(served) -> FluxLoopInputs:
    """Return the reference shot's entry read through the entry reader."""

    reopened, _, _ = served
    return read_flux_loop_inputs(reopened, shot=REFERENCE_SHOT)


def _weight(drives: DriveMap, channel: str) -> float:
    return drives.for_channel(channel).ampere_turns_per_ampere


@_needs_store
def test_the_entry_reader_reproduces_the_archive_loop_table(entry_inputs):
    """The entry's reconstruction table is the archive's own positions, in order."""

    reference = reconstruction_loop_positions(REFERENCE_SHOT)
    assert entry_inputs.loop_positions.shape == reference.shape
    np.testing.assert_allclose(
        entry_inputs.loop_positions, reference, rtol=1.0e-12, atol=0.0
    )
    assert [row.name for row in entry_inputs.loop_table] == list(entry_inputs.loop_rows)


@_needs_store
def test_the_entry_reader_reproduces_the_described_loops(served, entry_inputs):
    """The described loops are the registry's, read from the entry's records."""

    _, _, registry = served
    reference = described_loop_positions(registry.configuration.geometry)
    read_back = described_loop_positions(entry_inputs.geometry)
    np.testing.assert_array_equal(read_back, reference)


@_needs_store
def test_the_entry_reader_reproduces_the_ampere_turn_weights(served, entry_inputs):
    """Every weight is the one the description the entry copies fixes."""

    _, description, registry = served
    base = channel_drives(
        registry.configuration.geometry,
        read_coil_turns(description.ids["pf_active"]),
    )
    assert entry_inputs.drives.channels() == base.channels()
    for channel in base.channels():
        assert _weight(entry_inputs.drives, channel) == pytest.approx(
            _weight(base, channel), rel=1.0e-12, abs=0.0
        )


@_needs_store
def test_the_entry_reader_names_every_absent_quantity(entry_inputs):
    """The absent list is exactly the quantities this entry does not state."""

    assert set(entry_inputs.absent) == {
        "p6_lower",
        "p6_upper",
        ABSENT_CANDIDATE_SETTINGS,
    }
    assert ABSENT_RECONSTRUCTION_LOOP_TABLE not in entry_inputs.absent


@_needs_store
def test_an_entry_without_the_optional_quantities_still_completes(
    tmp_path, monkeypatch
):
    """Strip the optional records: completes with every optional quantity named."""

    import nova_ingest.mast_solve_input_ids as authoring

    for name in (
        "write_dispositions",
        "write_acquisition_scales",
        "write_sources",
    ):
        monkeypatch.setattr(authoring, name, lambda *args, **kwargs: None)
    reopened, _, _ = _serve(tmp_path)
    inputs = read_flux_loop_inputs(reopened, shot=REFERENCE_SHOT)

    assert inputs.solve_inputs.slice_count > 0
    for name in (
        ABSENT_DISPOSITIONS,
        ABSENT_CHANNEL_IDENTITY,
        ABSENT_SOURCE_PROVENANCE,
        ABSENT_CANDIDATE_SETTINGS,
        "p6_lower",
        "p6_upper",
    ):
        assert name in inputs.absent, name
    assert inputs.solve_inputs.corrections == ()
    assert inputs.solve_inputs.provenance == ()


@_needs_store
def test_a_perturbed_turn_count_changes_the_weights(tmp_path, entry_inputs):
    """A count edited in the written entry moves the weight the check reads.

    This is the control the equality comparisons above rest on: the entry's
    own turn count reaches the drive map, so a wrong count is caught rather
    than read.  The base weight is the unperturbed entry's; the perturbed
    entry is written and reopened through the same reader.
    """

    family = "p4_lower"
    channel = DERIVED_TURN_CHANNELS[family][1]

    perturbed_entry, _, _ = _serve(tmp_path, perturb_family=family)
    perturbed = read_flux_loop_inputs(perturbed_entry, shot=REFERENCE_SHOT)

    assert _weight(perturbed.drives, channel) == pytest.approx(
        _weight(entry_inputs.drives, channel) + 1.0
    )
    assert _weight(perturbed.drives, channel) != _weight(entry_inputs.drives, channel)
