"""Quantities an entry carries only when its source measured them.

A turn-count interval lives beside its count, a channel's disposition lives in
its validity flag, and the exact dispositions, acquisition settings and sources
live in ``ids_properties.provenance``.  Every reader returns the value the
payload holds or ``None``; none substitutes a zero.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import imas
import pytest
from imas.ids_defs import EMPTY_FLOAT, IDS_TIME_MODE_INDEPENDENT

from nova.imas.entry_quantities import (
    DISPOSITION_VALIDITY,
    EntrySource,
    read_acquisition_scales,
    read_candidate_settings,
    read_channel_dispositions,
    read_channel_validity,
    read_source_provenance,
    read_turn_uncertainties,
    validity_disposition,
    write_acquisition_scales,
    write_channel_validity,
    write_dispositions,
    write_sources,
    write_turn_uncertainty,
)
from nova.imas.machine_evidence import Uncertainty
from nova_ingest.mast_fitted_parameters import authored_turn_uncertainties
from nova.imas.dataset import open_db_entry
from nova_ingest.mast_description import DD_VERSION, publish_refined_artifact
from nova.imas.solve_inputs import (
    LOOP_FLUX_NAME,
    PROBE_FIELD_NAME,
    SHOT_STORE,
    read_solve_inputs,
)
from nova_ingest.mast_solve_input_ids import (
    build_solve_input_map,
    fill_solve_inputs,
    open_verified_description,
    write_and_reopen,
)

REFERENCE_SHOT = 21978
_needs_store = pytest.mark.skipif(
    not Path(SHOT_STORE).is_dir(), reason=f"no MAST store at {SHOT_STORE}"
)


@pytest.fixture
def pf_active():
    """One active-coil IDS with a single element to write a count into."""

    factory = imas.IDSFactory(version=DD_VERSION)
    active = factory.pf_active()
    active.ids_properties.homogeneous_time = IDS_TIME_MODE_INDEPENDENT
    active.coil.resize(1)
    active.coil[0].name = "p1_lower"
    active.coil[0].element.resize(1)
    return active


@pytest.fixture
def magnetics():
    """One magnetics IDS carrying a probe and a loop signal node."""

    factory = imas.IDSFactory(version=DD_VERSION)
    ids = factory.magnetics()
    ids.ids_properties.homogeneous_time = IDS_TIME_MODE_INDEPENDENT
    ids.b_field_pol_probe.resize(1)
    ids.flux_loop.resize(1)
    return ids


def _reopened(tmp_path, name, **ids):
    """Write every IDS into one entry, reopen it, and return what it carries."""

    uri = f"imas:hdf5?path={tmp_path / (name + '.nc')}"
    entry = imas.DBEntry(uri, "x", dd_version=DD_VERSION)
    try:
        for node in ids.values():
            entry.put(node)
    finally:
        entry.close()
    reopened = imas.DBEntry(uri, "r", dd_version=DD_VERSION)
    try:
        return {ids_name: reopened.get(ids_name) for ids_name in ids}
    finally:
        reopened.close()


def test_a_turn_interval_survives_a_written_entry(tmp_path, pf_active):
    """The count and its bounds round-trip, and the reader rebuilds the interval."""

    interval = Uncertainty(lower=13.0, upper=15.0, unit="turn")
    write_turn_uncertainty(pf_active.coil[0].element[0], value=14, uncertainty=interval)
    node = pf_active.coil[0].element[0]
    assert float(node.turns_with_sign_error_upper) == 1.0
    assert float(node.turns_with_sign_error_lower) == 1.0

    assert read_turn_uncertainties(pf_active) == {"p1_lower": interval}
    reopened = _reopened(tmp_path, "current", pf_active=pf_active)
    assert read_turn_uncertainties(reopened["pf_active"]) == {"p1_lower": interval}


def test_a_count_without_bounds_reads_absent(tmp_path, pf_active):
    """A measured count carries no interval rather than a zero-width one."""

    write_turn_uncertainty(pf_active.coil[0].element[0], value=14, uncertainty=None)
    node = pf_active.coil[0].element[0]
    assert float(node.turns_with_sign_error_upper) == EMPTY_FLOAT
    reopened = _reopened(tmp_path, "unbounded", pf_active=pf_active)
    assert read_turn_uncertainties(reopened["pf_active"]) is None


def test_an_element_with_no_count_reads_absent(pf_active):
    """An unset element states no interval at all."""

    assert read_turn_uncertainties(pf_active) is None


def test_each_disposition_reaches_its_flag(magnetics):
    """Non-zero codes name their word; a valid disposition takes the ordinary code."""

    write_channel_validity(magnetics.b_field_pol_probe[0].field, "refused")
    write_channel_validity(magnetics.flux_loop[0].flux, "unmeasured")
    assert read_channel_validity(magnetics.b_field_pol_probe[0].field) == -1
    assert read_channel_validity(magnetics.flux_loop[0].flux) == -2
    assert validity_disposition(-1) == "refused"
    assert validity_disposition(-2) == "unmeasured"

    write_channel_validity(magnetics.b_field_pol_probe[0].field, "measured")
    write_channel_validity(magnetics.flux_loop[0].flux, "bracketed")
    assert read_channel_validity(magnetics.b_field_pol_probe[0].field) == 0
    assert read_channel_validity(magnetics.flux_loop[0].flux) == 0
    assert validity_disposition(0) is None


def test_the_correction_records_survive_a_written_entry(tmp_path, magnetics):
    """The disposition, setting and source are all rebuilt from the entry."""

    write_dispositions(
        magnetics,
        path="magnetics",
        dispositions={"ccbv01": "measured", "fl_p6u_1": "unmeasured"},
    )
    write_acquisition_scales(
        magnetics, path="magnetics", scales={"ccbv01": 0.5, "fl_cc10": 2.0}
    )
    source = EntrySource(
        group="field",
        group_identity="mast-field",
        shot=21978,
        store="/store/shots",
        channels=("ccbv01", "fl_cc10"),
    )
    write_sources(magnetics, path="magnetics", sources=(source,))
    reopened = _reopened(tmp_path, "corrections", magnetics=magnetics)["magnetics"]

    assert read_channel_dispositions(reopened) == {
        "ccbv01": "measured",
        "fl_p6u_1": "unmeasured",
    }
    assert read_acquisition_scales(reopened) == {"ccbv01": 0.5, "fl_cc10": 2.0}
    assert read_source_provenance(reopened) == (source,)


def _assert_every_reader_reports_absence(tmp_path, magnetics, pf_active, *, name):
    """Run the absence assertions over one entry that carries none of these."""

    both = _reopened(tmp_path, name, magnetics=magnetics, pf_active=pf_active)
    reopened = both["magnetics"]
    assert read_turn_uncertainties(both["pf_active"]) is None
    assert read_channel_dispositions(reopened) is None
    assert read_acquisition_scales(reopened) is None
    assert read_source_provenance(reopened) is None
    assert read_channel_validity(reopened.b_field_pol_probe[0].field) is None
    assert read_candidate_settings(reopened) is None


def test_every_reader_reports_absence_on_an_entry_carrying_none(
    tmp_path, magnetics, pf_active
):
    """A source with nothing to say records nothing; no reader substitutes zero."""

    _assert_every_reader_reports_absence(tmp_path, magnetics, pf_active, name="bare")


def test_a_zero_returning_reader_fails_the_absence_test(
    tmp_path, magnetics, pf_active, monkeypatch
):
    """Negative control on the production reader.

    The function that decides an absent interval is replaced in
    :mod:`nova.imas.entry_quantities` with one reporting a zero, so the failure
    runs through the same path a consumer reads rather than a stand-in.  The
    absence assertion must raise, and the same assertion must pass again once the
    reader is restored.
    """

    import nova.imas.entry_quantities as entry_quantities

    def zero_reader(element):
        return 0.0

    monkeypatch.setattr(entry_quantities, "read_turn_uncertainty", zero_reader)
    assert read_turn_uncertainties(pf_active) == {"p1_lower": 0.0}
    with pytest.raises(AssertionError):
        _assert_every_reader_reports_absence(
            tmp_path, magnetics, pf_active, name="patched"
        )

    monkeypatch.undo()
    assert read_turn_uncertainties(pf_active) is None
    _assert_every_reader_reports_absence(
        tmp_path, magnetics, pf_active, name="restored"
    )


@pytest.fixture(scope="module")
def mast_description(tmp_path_factory):
    """Publish and open the refined MAST description, whose authoring measured turns."""

    artifact = publish_refined_artifact(tmp_path_factory.mktemp("refined") / "refined")
    return open_verified_description(artifact)


def test_the_mast_authoring_writes_the_intervals_it_measured(mast_description):
    """The published entry returns each interval the fitted payload holds."""

    measured = authored_turn_uncertainties()
    assert measured
    served = read_turn_uncertainties(mast_description.ids["pf_active"])
    assert served is not None
    assert set(served) == set(measured)
    for name, interval in measured.items():
        assert served[name] == interval


def test_a_description_carries_no_corrections_until_a_shot_fills_it(mast_description):
    """A description is geometry; the shot's corrections arrive with its samples."""

    magnetics = mast_description.ids["magnetics"]
    assert read_channel_dispositions(magnetics) is None
    assert read_acquisition_scales(magnetics) is None


def _served_reference_shot(tmp_path_factory):
    """Fill the reference shot's samples into a fresh description and reopen it,
    returning the reopened IDSs beside the payload that produced them."""

    from nova_ingest.mast_catalog_geometry import MachineGeometryRegistry

    from nova_ingest.mast_description import REPRESENTATIVE_SHOT

    artifact = publish_refined_artifact(tmp_path_factory.mktemp("shot") / "refined")
    description = open_verified_description(artifact)
    selection = MachineGeometryRegistry.default().select(REPRESENTATIVE_SHOT)
    families = selection.configuration.geometry["magnetics"]["poloidal_probes"]
    source_map = build_solve_input_map(description, families, shot=REFERENCE_SHOT)
    signals = read_solve_inputs(source_map, REFERENCE_SHOT)
    fill_solve_inputs(description.ids, signals, signals.source_map)
    reopened = write_and_reopen(
        description.ids,
        tmp_path_factory.mktemp("served") / "solve_inputs",
        dd_version=description.dd_version,
    )
    return reopened, signals


@_needs_store
def test_the_reference_shot_writes_the_corrections_its_payload_holds(tmp_path_factory):
    """Every corrected channel reaches the entry and the record rebuilds the payload."""

    reopened, signals = _served_reference_shot(tmp_path_factory)
    magnetics = reopened["magnetics"]
    payload = {row.channel: row.disposition for row in signals.scale_corrections}
    recorded = read_channel_dispositions(magnetics)
    assert recorded is not None
    assert set(recorded) <= set(payload)
    for channel, word in recorded.items():
        assert payload[channel] == word

    expected = {
        row.channel: row.scale
        for row in signals.scale_corrections
        if row.applied and row.scale != 1.0
    }
    assert read_acquisition_scales(magnetics) == (expected or None)
    sources = read_source_provenance(magnetics)
    assert sources is not None
    for source in sources:
        assert source.shot == REFERENCE_SHOT
        assert source.channels


@_needs_store
def test_each_described_sensor_carries_the_disposition_the_payload_records(
    tmp_path_factory,
):
    """The flag and the record agree, so neither can drift from the payload alone."""

    reopened, signals = _served_reference_shot(tmp_path_factory)
    magnetics = reopened["magnetics"]
    corrections = {row.channel: row for row in signals.scale_corrections}
    seen = 0
    for signal in signals.source_map.signals:
        correction = corrections.get(signal.source_channel)
        if correction is None:
            continue
        if signal.standard_name == PROBE_FIELD_NAME:
            node = magnetics.b_field_pol_probe[signal.target_index].field
        elif signal.standard_name == LOOP_FLUX_NAME:
            node = magnetics.flux_loop[signal.target_index].flux
        else:
            continue
        assert DISPOSITION_VALIDITY[correction.disposition] == read_channel_validity(
            node
        )
        seen += 1
    assert seen


@pytest.fixture(scope="module")
def diiid_entry(tmp_path_factory):
    """Write the DIII-D reference description the ingest member authors."""

    ids_module = pytest.importorskip("nova_ingest.diiid_machine_ids")
    artifact_module = pytest.importorskip("nova_ingest.diiid_machine_artifact")
    if not Path(ids_module.SOURCE_PATH).is_file():
        pytest.skip("the authoritative DIII-D netCDF source is not mounted")
    output = tmp_path_factory.mktemp("diiid") / "diiid_machine_description.nc"
    artifact_module._write_and_verify_ids(ids_module.build_diiid_machine_ids(), output)
    return output, ids_module.latest_published_dd_version()


def test_the_diiiid_entry_reports_each_quantity_absent(diiid_entry):
    """A source that measured none of these leaves nothing for a reader to read."""

    path, dd_version = diiid_entry
    entry = open_db_entry(path, "r", dd_version=dd_version)
    try:
        pf_active = entry.get("pf_active")
        magnetics = entry.get("magnetics")
    finally:
        entry.close()

    assert read_turn_uncertainties(pf_active) is None
    assert read_channel_dispositions(magnetics) is None
    assert read_acquisition_scales(magnetics) is None
    assert read_source_provenance(magnetics) is None
    assert read_candidate_settings(magnetics) is None
    assert read_channel_validity(magnetics.b_field_pol_probe[0].field) is None


def test_a_quantity_with_no_dictionary_home_is_named_and_read_absent(magnetics):
    """The candidate ladder has nowhere to live, so it is named rather than faked."""

    assert read_candidate_settings(magnetics) is None


def test_the_absence_test_turns_red_under_a_zero_reader_in_its_own_process(tmp_path):
    """The real absence test, run in a subprocess with the production reader patched.

    The plugin patches the module attribute the production path resolves at call
    time, so the collected test runs unmodified against a reader that reports
    zero.  Its nonzero exit is the control: the absence test is not vacuous.
    """

    plugin = tmp_path / "zero_reader_plugin.py"
    plugin.write_text(
        "import nova.imas.entry_quantities as entry_quantities\n"
        "\n"
        "\n"
        "def pytest_configure(config):\n"
        "    entry_quantities.read_turn_uncertainty = lambda element: 0.0\n",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[1]
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(root), str(tmp_path)]),
        JAX_PLATFORMS="cpu",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "zero_reader_plugin",
            "-q",
            "tests/test_entry_quantities.py"
            "::test_every_reader_reports_absence_on_an_entry_carrying_none",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode != 0
    assert "AssertionError" in completed.stdout + completed.stderr


def test_elements_that_agree_on_their_interval_state_one(pf_active):
    """Two elements carrying the same interval are the ordinary multi-element coil.

    Each element read builds its own interval object, so the agreement is between
    equal values and not between the same object.
    """

    interval = Uncertainty(lower=13.0, upper=15.0, unit="turn")
    pf_active.coil[0].element.resize(2)
    for element in pf_active.coil[0].element:
        write_turn_uncertainty(element, value=14, uncertainty=interval)

    assert read_turn_uncertainties(pf_active) == {"p1_lower": interval}
