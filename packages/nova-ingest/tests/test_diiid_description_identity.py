"""The member authors the DIII-D description once; nova reads it back unchanged.

The member writes the machine description to an IMAS entry. This gate reads
that entry through nova's generic readers and requires every array the forward
solve consumes to be bit-identical to the arrays the authoring produced in
memory. It is the round-trip half of the seam: the entry is the only channel
between the two sides.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from nova.equilibrium.wall_mask import wall_units_from_ids
from nova.imas.dataset import open_db_entry
from nova_ingest.diiid_description import (
    F_COILS,
    POLOIDAL_CONDUCTORS,
    active_coil_response_from_imas,
)
from nova_ingest.diiid_machine_artifact import (
    _write_and_verify_ids,
    publish_diiid_machine_artifact,
)
from nova_ingest.diiid_machine_ids import (
    SOURCE_PATH,
    build_diiid_machine_ids,
    latest_published_dd_version,
    machine_ids_snapshot,
)


REFERENCE_SHOT = Path(
    "/work/projects/imas_gpu/sophelio/raw/data/diii_d_train/d3d_shot_00000c4a7b.parquet"
)
REPOSITORY = Path(__file__).resolve().parents[3]


def _reference_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return the reference shot's EFIT grid as the solve evaluates it."""

    table = pq.read_table(REFERENCE_SHOT, columns=["efit_grid_R", "efit_grid_Z"])
    radius = np.asarray(table.column("efit_grid_R").to_pylist()[0], dtype=float)
    height = np.asarray(table.column("efit_grid_Z").to_pylist()[0], dtype=float)
    return radius, height


def _leaf_arrays(path: Path, dd_version: str) -> dict[str, np.ndarray]:
    """Every description leaf, read back from a written entry."""

    with open_db_entry(path, "r", dd_version=dd_version) as entry:
        ids = {
            name: entry.get(name, autoconvert=False)
            for name in ("wall", "pf_active", "magnetics")
        }
    arrays: dict[str, np.ndarray] = {}
    for name, leaves in machine_ids_snapshot(ids).items():
        for leaf, value in leaves.items():
            arrays[f"{name}.{leaf}"] = np.asarray(value)
    return arrays


def _memory_arrays(bundle) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for name, leaves in machine_ids_snapshot(bundle.ids).items():
        for leaf, value in leaves.items():
            arrays[f"{name}.{leaf}"] = np.asarray(value)
    return arrays


def _consumed_arrays(path: Path, dd_version: str) -> dict[str, np.ndarray]:
    """The forward solve's inputs, read through nova's generic readers."""

    radius, height = _reference_grid()
    _, responses, _ = active_coil_response_from_imas(
        path, dd_version, POLOIDAL_CONDUCTORS, radius, height
    )
    with open_db_entry(path, "r", dd_version=dd_version) as entry:
        units = wall_units_from_ids(entry.get("wall", autoconvert=False))
        magnetics = entry.get("magnetics", autoconvert=False)
        probe_r = np.asarray(
            [float(probe.position.r) for probe in magnetics.b_field_pol_probe],
            dtype=float,
        )
        probe_z = np.asarray(
            [float(probe.position.z) for probe in magnetics.b_field_pol_probe],
            dtype=float,
        )
    arrays: dict[str, np.ndarray] = {
        "active_coil_response": np.asarray(responses, dtype=float),
        "probe_position_r": probe_r,
        "probe_position_z": probe_z,
        "target_radius": np.asarray(radius, dtype=float),
        "target_height": np.asarray(height, dtype=float),
        "wall_unit_count": np.asarray(len(units)),
    }
    for index, unit in enumerate(units):
        arrays[f"wall_unit_{index}_radius"] = np.asarray(unit.r, dtype=float)
        arrays[f"wall_unit_{index}_height"] = np.asarray(unit.z, dtype=float)
    return arrays


def _require_source() -> None:
    if not SOURCE_PATH.is_file():
        pytest.skip("the authoritative DIII-D netCDF source is not mounted")
    if not REFERENCE_SHOT.is_file():
        pytest.skip("the reference shot parquet is not mounted")


@pytest.fixture(scope="module")
def authored():
    _require_source()
    return build_diiid_machine_ids()


@pytest.fixture(scope="module")
def published(authored, tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("diiid-identity")
    output = directory / "diiid_machine_description.nc"
    publish_diiid_machine_artifact(
        repository="ghcr.io/test-account/diii-d-machine-description",
        cache_directory=directory / "cache",
        source_path=SOURCE_PATH,
        output=output,
        receipt_path=directory / "artifact.receipt.json",
        manifest_path=directory / "diiid_machine_description.manifest.json",
        recipe_path=directory / "PUBLISH.md",
    )
    return output


def test_the_member_writes_the_description_it_authored(authored, published):
    dd_version = latest_published_dd_version()
    memory = _memory_arrays(authored)
    written = _leaf_arrays(published, dd_version)

    assert set(written) == set(memory), sorted(set(written) ^ set(memory))
    for name in sorted(memory):
        assert written[name].dtype == memory[name].dtype, name
        assert written[name].shape == memory[name].shape, name
        assert np.array_equal(written[name], memory[name]), name


def test_nova_generic_readers_return_the_consumed_arrays(published):
    dd_version = latest_published_dd_version()
    consumed = _consumed_arrays(published, dd_version)

    radius, height = _reference_grid()
    assert consumed["active_coil_response"].shape == (
        len(POLOIDAL_CONDUCTORS),
        radius.size,
    )
    assert np.all(np.isfinite(consumed["active_coil_response"]))
    assert consumed["wall_unit_count"] > 0
    assert consumed["probe_position_r"].size > 0
    assert consumed["target_radius"].shape == consumed["target_height"].shape


def test_a_perturbed_coil_turn_count_fails_the_identity_comparison(
    authored, tmp_path
):
    dd_version = latest_published_dd_version()
    clean = tmp_path / "clean.nc"
    _write_and_verify_ids(authored, clean)
    reference = _consumed_arrays(clean, dd_version)

    perturbed = build_diiid_machine_ids()
    coil = next(
        coil
        for coil in perturbed.ids["pf_active"].coil
        if str(coil.name) == F_COILS[0]
    )
    element = coil.element[0]
    element.turns_with_sign = float(element.turns_with_sign) + 1.0
    after_path = tmp_path / "perturbed.nc"
    _write_and_verify_ids(perturbed, after_path)
    after = _consumed_arrays(after_path, dd_version)

    assert not np.array_equal(
        after["active_coil_response"], reference["active_coil_response"]
    )
    assert np.array_equal(after["probe_position_r"], reference["probe_position_r"])