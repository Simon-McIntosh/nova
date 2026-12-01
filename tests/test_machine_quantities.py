"""The per-slice tables a served shot writes into its machine entry.

The reconstruction's loop table and the solve-input coil columns have no
dedicated structure, so the entry carries them in the nearest field the
dictionary offers and states in provenance what the fields alone do not say.
These tests hold the readers to the payload the analysis consumes today, and
they fail when a column the entry does not state is passed over silently.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nova.catalog.mast_geometry import MachineGeometryRegistry
from nova.imas.entry_quantities import read_coil_feed_relation
from nova.imas.machine_quantities import (
    RECONSTRUCTION_LOOP_TYPE,
    read_reconstruction_loop_table,
    read_solve_input_coil_columns,
)
from nova.imas.mast_geometry import REPRESENTATIVE_SHOT, publish_refined_artifact
from nova.imas.mast_solve_input_ids import (
    build_solve_input_map,
    fill_solve_inputs,
    open_verified_description,
    write_and_reopen,
)
from nova.imas.mast_solve_inputs import (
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
    described_loops = len(description.ids["magnetics"].flux_loop)
    signals = read_solve_inputs(source_map, REFERENCE_SHOT)
    fill_solve_inputs(description.ids, signals, signals.source_map)
    reopened = write_and_reopen(
        description.ids,
        tmp_path_factory.mktemp("served") / "solve_inputs",
        dd_version=description.dd_version,
    )
    payload = read_corrected_solve_inputs(REFERENCE_SHOT)
    return reopened, payload, described_loops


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
    """Every measured loop is present, with its position and toroidal span."""

    reopened, _, described_loops = served_shot
    magnetics = reopened["magnetics"]
    table = read_reconstruction_loop_table(magnetics)
    assert table is not None
    assert len(table) == RECONSTRUCTION_LOOP_COUNT == 46
    assert table == reconstruction_loop_table(REFERENCE_SHOT)

    described = [
        loop
        for loop in magnetics.flux_loop
        if int(loop.type.index) != RECONSTRUCTION_LOOP_TYPE
    ]
    assert len(described) == described_loops
    assert len(described) + len(table) == len(magnetics.flux_loop)


@_needs_store
def test_a_description_with_no_shot_carries_no_shot_quantities(tmp_path):
    """The tables belong to the shot; the description alone states none of them."""

    artifact = publish_refined_artifact(tmp_path / "refinement")
    description = open_verified_description(artifact)
    magnetics = description.ids["magnetics"]
    pf_active = description.ids["pf_active"]
    assert read_reconstruction_loop_table(magnetics) is None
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


@_needs_store
def test_an_entry_written_without_p6_lower_fails_naming_that_column(tmp_path):
    """The completeness test, run in a subprocess on an entry that drops p6_lower.

    The patch removes p6_lower from the map the authoring path names its absent
    columns from, so the entry is written by the production path and genuinely
    states nothing for that coil.  The collected test runs unmodified; its
    nonzero exit and the named column are the control that the check is not
    vacuous.
    """

    plugin = tmp_path / "drop_p6_lower_plugin.py"
    plugin.write_text(
        "import dataclasses\n"
        "\n"
        "import nova.imas.mast_solve_input_ids as authoring\n"
        "\n"
        "\n"
        "def pytest_configure(config):\n"
        "    original = authoring._write_coil_columns\n"
        "\n"
        "    def without_p6_lower(pf_active, written, source_map):\n"
        "        filtered = dataclasses.replace(\n"
        "            source_map,\n"
        "            blocked=tuple(\n"
        "                row\n"
        "                for row in source_map.blocked\n"
        "                if 'p6_lower' not in row.target_path\n"
        "            ),\n"
        "        )\n"
        "        original(pf_active, written, filtered)\n"
        "\n"
        "    authoring._write_coil_columns = without_p6_lower\n",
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
            "drop_p6_lower_plugin",
            "-q",
            "tests/test_machine_quantities.py"
            "::test_every_described_coil_states_its_column",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "p6_lower" in output
