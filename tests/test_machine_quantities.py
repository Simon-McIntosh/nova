"""The per-slice tables a served shot writes into its machine entry.

The reconstruction's loop table and the solve-input coil columns have no
dedicated structure, so the entry carries them in the nearest field the
dictionary offers and states in provenance what the fields alone do not say.
These tests hold the readers to the payload the analysis consumes today, hold
the reconstruction table out of the sensor set a generic magnetics reader reads,
and they fail when a column the entry does not state is passed over silently.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nova_ingest.mast_catalog_geometry import MachineGeometryRegistry
from nova.imas.entry_quantities import read_coil_feed_relation
from nova.imas.io_magnetics import Magnetics
from nova.imas.reconstruction_loop import (
    RECONSTRUCTION_LOOP_TYPE,
    RECONSTRUCTION_OCCURRENCE,
    read_reconstruction_loop_table,
    read_solve_input_coil_columns,
)
from nova_ingest.mast_description import REPRESENTATIVE_SHOT, publish_refined_artifact
from nova_ingest.mast_solve_input_ids import (
    build_solve_input_map,
    fill_solve_inputs,
    open_verified_description,
    write_and_reopen,
)
from nova.imas.solve_inputs import (
    RECONSTRUCTION_LOOP_COUNT,
    SHOT_STORE,
    read_corrected_solve_inputs,
    read_solve_inputs,
    reconstruction_loop_table,
)

REFERENCE_SHOT = 21978

_needs_store = pytest.mark.skipif(
    not Path(SHOT_STORE).is_dir(), reason=f"no MAST store at {SHOT_STORE}"
)


@pytest.fixture(scope="module")
def served_shot(tmp_path_factory):
    """Fill the reference shot into a fresh description and reopen what it wrote."""

    artifact = publish_refined_artifact(tmp_path_factory.mktemp("shot") / "refined")
    description = open_verified_description(artifact)
    selection = MachineGeometryRegistry.default().select(REPRESENTATIVE_SHOT)
    families = selection.configuration.geometry["magnetics"]["poloidal_probes"]
    source_map = build_solve_input_map(description, families, shot=REFERENCE_SHOT)
    described_names = [
        str(loop.name) for loop in description.ids["magnetics"].flux_loop
    ]
    signals = read_solve_inputs(source_map, REFERENCE_SHOT)
    fill = fill_solve_inputs(description.ids, signals, signals.source_map)
    assert fill.reconstruction is not None
    reopened = write_and_reopen(
        description.ids,
        tmp_path_factory.mktemp("served") / "solve_inputs",
        dd_version=description.dd_version,
        extra_occurrences=(
            ("magnetics", RECONSTRUCTION_OCCURRENCE, fill.reconstruction),
        ),
    )
    payload = read_corrected_solve_inputs(REFERENCE_SHOT)
    return reopened, payload, described_names


def _reconstruction(reopened):
    return reopened[("magnetics", RECONSTRUCTION_OCCURRENCE)]


def _assert_every_described_coil_states_its_column(columns):
    """Fail, naming the coils, when the entry passes over a column silently."""

    assert columns.unaccounted == (), (
        "the entry states no solve-input column for "
        f"{list(columns.unaccounted)}: a solve reading it would get a zero"
    )


def _absent(columns):
    return sorted(columns.absent)


def _payload_column(payload, name):
    return payload.coil_currents_a[:, payload.coil_channels.index(name)]


@_needs_store
def test_the_entry_carries_the_reconstruction_loop_table(served_shot):
    """The table reads back whole from the occurrence of its own."""

    reopened, _, _ = served_shot
    table = read_reconstruction_loop_table(_reconstruction(reopened))
    assert table is not None
    assert len(table) == RECONSTRUCTION_LOOP_COUNT == 46
    assert table == reconstruction_loop_table(REFERENCE_SHOT)


@_needs_store
def test_the_table_carries_only_dictionary_loop_types(served_shot):
    """Every loop in the table's home is a poloidal-flux loop, not a private index."""

    reopened, _, _ = served_shot
    magnetics = _reconstruction(reopened)
    assert len(magnetics.flux_loop) == RECONSTRUCTION_LOOP_COUNT
    assert {int(loop.type.index) for loop in magnetics.flux_loop} == {
        RECONSTRUCTION_LOOP_TYPE
    }
    assert all(str(loop.type.name) == "poloidal_flux" for loop in magnetics.flux_loop)


@_needs_store
def test_the_generic_magnetics_reader_sees_only_the_described_loops(served_shot):
    """A reader that filters on nothing returns the machine's sensors alone."""

    reopened, _, described_names = served_shot
    reader = Magnetics(ids=reopened["magnetics"])
    names = reader["flux_loop"]["name"].tolist()
    assert len(described_names) == 80
    assert names == described_names
    assert len(reader.ids.flux_loop) == 80


@_needs_store
def test_every_reconstruction_loop_carries_the_source_arrays_own_position(served_shot):
    """Read the store's arrays directly, so the table cannot agree with itself."""

    import zarr

    from nova.imas.solve_inputs import reconstruction_loop_rows

    reopened, _, _ = served_shot
    table = {
        row.name: row
        for row in read_reconstruction_loop_table(_reconstruction(reopened)) or ()
    }
    group = zarr.open_group(f"{Path(SHOT_STORE)}/{REFERENCE_SHOT}.zarr", mode="r")
    reconstruction = group["efm"]
    radius = np.asarray(reconstruction["silop_r"][...], dtype=float)
    height = np.asarray(reconstruction["silop_z"][...], dtype=float)
    span = np.asarray(reconstruction["silop_dphi"][...], dtype=float)
    rows = reconstruction_loop_rows()
    assert len(table) == RECONSTRUCTION_LOOP_COUNT == len(rows) == len(radius)
    assert set(table) == set(rows)
    for name, index in rows.items():
        row = table[name]
        assert row.radius == float(radius[index]), name
        assert row.height == float(height[index]), name
        assert row.toroidal_span == float(span[index]), name


@_needs_store
def test_a_sensor_set_of_the_tables_own_type_is_still_refused(tmp_path):
    """The occurrence's own marker decides; a matching loop type is not enough."""

    artifact = publish_refined_artifact(tmp_path / "refinement")
    description = open_verified_description(artifact)
    sensors = description.ids["magnetics"]
    for loop in sensors.flux_loop:
        loop.type.index = RECONSTRUCTION_LOOP_TYPE
        loop.type.name = "poloidal_flux"
    with pytest.raises(ValueError, match="not the table's occurrence"):
        read_reconstruction_loop_table(sensors)


@_needs_store
def test_a_description_with_no_shot_carries_no_shot_quantities(tmp_path):
    """The tables belong to the shot; the description alone states none of them."""

    artifact = publish_refined_artifact(tmp_path / "refinement")
    description = open_verified_description(artifact)
    with pytest.raises(ValueError, match="not the table's occurrence"):
        read_reconstruction_loop_table(description.ids["magnetics"])
    pf_active = description.ids["pf_active"]
    assert read_solve_input_coil_columns(pf_active) is None
    assert read_coil_feed_relation(pf_active) is None


@_needs_store
def test_every_written_coil_column_reads_as_the_payload(served_shot):
    """Each column the entry states is the value the analysis consumes today."""

    reopened, payload, _ = served_shot
    columns = read_solve_input_coil_columns(reopened["pf_active"])
    assert columns is not None
    assert set(columns.columns) == set(payload.coil_channels)
    assert columns.unaccounted == ()
    for name, values in columns.currents.items():
        assert np.array_equal(values, _payload_column(payload, name))


@_needs_store
def test_the_solenoid_column_is_whole_through_its_recorded_feed_relation(served_shot):
    """The entry carries the conductor current; the record makes it the feed column."""

    reopened, payload, _ = served_shot
    pf_active = reopened["pf_active"]
    relation = read_coil_feed_relation(pf_active)
    assert relation == {"sol": 2.0}

    coil = next(coil for coil in pf_active.coil if str(coil.name) == "sol")
    entry = np.asarray(coil.current.data, dtype=float)
    feed = _payload_column(payload, "sol")
    assert not np.array_equal(entry, feed)
    assert np.array_equal(entry * relation["sol"], feed)


@_needs_store
def test_the_entry_names_the_columns_its_source_cannot_provide(served_shot):
    """Both p6 columns read absent, and the record carries the reason."""

    reopened, _, _ = served_shot
    columns = read_solve_input_coil_columns(reopened["pf_active"])
    assert _absent(columns) == ["p6_lower", "p6_upper"]
    for name, reason in columns.absent.items():
        assert name in reason
        assert "turn count unset" in reason


@_needs_store
def test_every_described_coil_states_its_column(served_shot):
    """No described coil is neither written nor named absent."""

    reopened, _, _ = served_shot
    columns = read_solve_input_coil_columns(reopened["pf_active"])
    _assert_every_described_coil_states_its_column(columns)


def _run_under_plugin(tmp_path, plugin_source, node_id, log_name):
    """Run one collected test under a plugin; return the process and its log.

    The plugin patches the production authoring path, so the entry is written by
    that path and carries a genuine defect rather than a fabricated one.  The run
    is captured under this test's own temporary directory, which is the only
    place a test writes.
    """

    plugin = tmp_path / f"{log_name}_plugin.py"
    plugin.write_text(plugin_source, encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    # The plugin is imported by pytest before any conftest runs, so the member
    # root the root conftest would add must already be on this path: the
    # preamble imports the authoring module from the member by name.
    member = root / "packages" / "nova-ingest"
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(root), str(member), str(tmp_path)]),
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
            plugin.stem,
            "-q",
            node_id,
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=2400,
    )
    logs = tmp_path / "control_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{log_name}.log"
    log.write_text(
        f"$ pytest -p {plugin.stem} -q {node_id}\n"
        f"EXIT={completed.returncode}\n\n" + completed.stdout + completed.stderr,
        encoding="utf-8",
    )
    return completed, log


def _assert_control_reddens(completed, log, needle):
    """The control failed, and the log it wrote says so with the named identity."""

    text = log.read_text(encoding="utf-8")
    assert completed.returncode != 0
    assert f"EXIT={completed.returncode}" in text
    assert needle in text


_AUTHORING_PREAMBLE = (
    "import dataclasses\n"
    "\n"
    "import numpy as np\n"
    "\n"
    "import nova_ingest.mast_solve_input_ids as authoring\n"
    "\n"
    "def pytest_configure(config):\n"
)


@_needs_store
def test_an_entry_missing_a_reconstruction_loop_fails_the_table_test(tmp_path):
    """Drop the last loop on the way to the occurrence; the table test names it."""

    completed, log = _run_under_plugin(
        tmp_path,
        _AUTHORING_PREAMBLE
        + "    original = authoring.write_reconstruction_loop_table\n"
        "\n"
        "    def without_last(magnetics, loops):\n"
        "        original(magnetics, tuple(loops)[:-1])\n"
        "\n"
        "    authoring.write_reconstruction_loop_table = without_last\n",
        "tests/test_machine_quantities.py"
        "::test_the_entry_carries_the_reconstruction_loop_table",
        "control_missing_reconstruction_loop",
    )
    _assert_control_reddens(completed, log, "46")


@_needs_store
def test_a_solenoid_without_the_feed_relation_fails_the_solenoid_test(tmp_path):
    """Write the conductor current with no relation recorded; the test names sol."""

    completed, log = _run_under_plugin(
        tmp_path,
        _AUTHORING_PREAMBLE + "    original = authoring.write_coil_feed_relation\n"
        "\n"
        "    def no_relation(ids, *, path, factors):\n"
        "        return None\n"
        "\n"
        "    authoring.write_coil_feed_relation = no_relation\n",
        "tests/test_machine_quantities.py"
        "::test_the_solenoid_column_is_whole_through_its_recorded_feed_relation",
        "control_solenoid_without_feed_relation",
    )
    _assert_control_reddens(completed, log, "sol")


@_needs_store
def test_an_entry_that_fabricates_a_p6_column_fails_the_absence_test(tmp_path):
    """Write a p6_lower the source cannot provide; the absence test names it."""

    completed, log = _run_under_plugin(
        tmp_path,
        _AUTHORING_PREAMBLE + "    original = authoring._write_coil_columns\n"
        "\n"
        "    def with_fabricated_p6_lower(pf_active, written, source_map):\n"
        "        filtered = dataclasses.replace(\n"
        "            source_map,\n"
        "            blocked=tuple(\n"
        "                row\n"
        "                for row in source_map.blocked\n"
        "                if 'p6_lower' not in row.target_path\n"
        "            ),\n"
        "        )\n"
        "        original(pf_active, written, filtered)\n"
        "        template = next(\n"
        "            (\n"
        "                coil\n"
        "                for coil in pf_active.coil\n"
        "                if np.size(coil.current.data)\n"
        "            ),\n"
        "            None,\n"
        "        )\n"
        "        for coil in pf_active.coil:\n"
        "            if str(coil.name) == 'p6_lower' and template is not None:\n"
        "                coil.current.data = (\n"
        "                    np.asarray(template.current.data, dtype=float) * 0.0\n"
        "                )\n"
        "                coil.current.time = np.asarray(\n"
        "                    template.current.time, dtype=float\n"
        "                )\n"
        "\n"
        "    authoring._write_coil_columns = with_fabricated_p6_lower\n",
        "tests/test_machine_quantities.py"
        "::test_the_entry_names_the_columns_its_source_cannot_provide",
        "control_fabricated_p6_column",
    )
    _assert_control_reddens(completed, log, "p6_lower")
