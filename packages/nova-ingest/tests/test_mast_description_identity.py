"""The member authors the MAST description once; nova reads it back unchanged.

The member writes the reference shot's machine description -- active coils,
passive structures, measured signals, toroidal field and wall -- to one IMAS
entry.  This gate reads that entry back through nova's generic readers and
requires every array a forward solve consumes to carry the value the base
revision built for the same shot: bit for bit, with no array needing a tolerance
because no reader reorders a sum.  The combined digests below were measured at
the base revision, from the same authoring at its pre-move module names, so the
comparison is against that revision rather than against itself.

Perturbing one coil turn count inside the written entry is the negative
control: the consumed arrays must differ, and the gate's comparison must say so.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import imas.util
import numpy as np
import pytest

from nova.equilibrium.wall_mask import wall_units_from_ids
from nova.imas.dataset import open_db_entry
from nova.imas.solve_inputs import describe_machine
from nova_ingest.mast_catalog_geometry import MachineGeometryRegistry
from nova_ingest.mast_description import (
    DD_VERSION,
    artifact_shot_ranges,
    author_refined_ids,
    write_and_reopen,
)

REFERENCE_SHOT = 21978
"""The MAST shot the seam record names as its reference."""

BASE_SHA = "d93c847958a54832b45bb8b16a380662b6d660ff"
"""The revision the combined digests below were measured at."""

BASE_COMBINED = {
    "authored": "c8da2f1ef26caa66eb5ef8d24001fb5dc760bda1fcd8ada7bb3ac8af40e43d18",
    "consumed": "cead0e5ef38c49cbab1a6a4f140bb82bb3f28906320272cb4865c4fe2b17ecce",
    "written": "c8da2f1ef26caa66eb5ef8d24001fb5dc760bda1fcd8ada7bb3ac8af40e43d18",
}
"""What the base revision's authoring produced, as one digest per group."""

BASE_COUNTS = {
    "authored_leaves": 4692,
    "coils": 13,
    "consumed_arrays": 11,
    "loops": 44,
    "passive_loops": 16,
    "probes": 139,
    "wall_units": 1,
}

DESCRIPTION_IDS = ("pf_active", "pf_passive", "wall", "magnetics", "tf")


def _leaf_bytes(value: Any) -> bytes:
    if isinstance(value, str):
        return ("str:" + value).encode()
    array = np.asarray(value)
    if array.dtype == object:
        return ("obj:" + repr(value)).encode()
    array = np.ascontiguousarray(array)
    return b"|".join(
        (str(array.dtype).encode(), repr(array.shape).encode(), array.tobytes())
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_leaf_bytes(value)).hexdigest()


def _ids_leaves(ids: Any) -> dict[str, Any]:
    """Every leaf the dictionary carries, keyed by a path carrying an ordinal.

    The dictionary's traversal names a path without its array index, so two
    coils share ``coil/name``.  The ordinal makes the key unique per occurrence
    while keeping it stable across repeated runs of the same authoring.
    """

    leaves: dict[str, Any] = {}
    seen: dict[str, int] = {}
    for node in imas.util.tree_iter(ids, leaf_only=True, visit_empty=False):
        if not node.has_value:
            continue
        path = str(node.metadata.path)
        ordinal = seen.get(path, 0)
        seen[path] = ordinal + 1
        leaves[f"{path}#{ordinal}"] = node.value
    return leaves


def _digests(counts: dict[str, Any]) -> dict[str, Any]:
    return {key: _digest(value) for key, value in counts.items()}


def _combined(digests: dict[str, str]) -> str:
    return hashlib.sha256(
        "".join(f"{key}={digests[key]}\n" for key in sorted(digests)).encode()
    ).hexdigest()


def _consumed_arrays(ids: dict[str, Any], drives: Any) -> dict[str, Any]:
    """The arrays a forward solve reads out of the written entry."""

    machine = describe_machine(ids, dd_version=DD_VERSION, drives=drives)
    arrays: dict[str, Any] = {
        "coils": np.asarray(machine.coils),
        "probes": np.asarray(machine.probes),
        "probe_poses": machine.probe_poses,
        "loops": np.asarray(machine.loops),
        "loop_positions": machine.loop_positions,
        "passive_loops": np.asarray(machine.passive_loops),
        "passive_element_counts": np.asarray(
            [machine.passive_elements[name] for name in machine.passive_loops]
        ),
        "turns": np.asarray(
            [
                np.nan if machine.turns[name] is None else machine.turns[name]
                for name in machine.coils
            ],
            dtype=float,
        ),
    }
    units = wall_units_from_ids(ids["wall"])
    arrays["wall_unit_count"] = np.asarray(len(units))
    for index, unit in enumerate(units):
        arrays[f"wall_unit_{index}_radius"] = np.asarray(unit.r, dtype=float)
        arrays[f"wall_unit_{index}_height"] = np.asarray(unit.z, dtype=float)
    return arrays


def _written_counts(ids: dict[str, Any]) -> dict[str, Any]:
    leaves: dict[str, Any] = {}
    for name in DESCRIPTION_IDS:
        for path, value in _ids_leaves(ids[name]).items():
            leaves[f"{name}/{path}"] = value
    return leaves


@pytest.fixture(scope="module")
def authored():
    """Author the reference shot's description once."""

    registry = MachineGeometryRegistry.default()
    ranges = artifact_shot_ranges(registry)
    return author_refined_ids(
        registry.select(REFERENCE_SHOT),
        first_shot=min(row.first_shot for row in ranges),
        last_shot=max(row.last_shot for row in ranges),
    )


@pytest.fixture(scope="module")
def entry(authored, tmp_path_factory) -> tuple[Path, dict[str, Any]]:
    """Write the description to one IMAS entry and read it back."""

    directory = tmp_path_factory.mktemp("mast-description")
    path = directory / "description"
    opened = write_and_reopen(authored, path)
    return path, opened


def test_the_entry_carries_every_description_IDS(authored, entry):
    path, opened = entry
    assert (path / "master.h5").is_file()
    assert set(opened) == set(authored.ids)
    for name in DESCRIPTION_IDS:
        written_version = str(opened[name].ids_properties.version_put.data_dictionary)
        assert written_version == DD_VERSION, name


def test_the_written_entry_reproduces_the_authored_leaves(authored, entry):
    _path, opened = entry
    memory = _digests(_written_counts(authored.ids))
    written = _digests(_written_counts(opened))

    assert set(written) == set(memory), sorted(set(written) ^ set(memory))
    differing = sorted(key for key in memory if memory[key] != written[key])
    assert not differing, differing[:10]
    assert _combined(written) == BASE_COMBINED["authored"]


def test_nova_generic_readers_return_the_consumed_arrays(authored, entry):
    _path, opened = entry
    consumed = _digests(_consumed_arrays(opened, authored.drives))
    from_memory = _digests(_consumed_arrays(authored.ids, authored.drives))

    assert set(consumed) == set(from_memory)
    differing = sorted(key for key in consumed if consumed[key] != from_memory[key])
    assert not differing, differing
    assert _combined(consumed) == BASE_COMBINED["consumed"]


def test_the_description_carries_the_components_a_solve_reads(authored, entry):
    _path, opened = entry
    arrays = _consumed_arrays(opened, authored.drives)

    assert arrays["coils"].size == BASE_COUNTS["coils"]
    assert arrays["probes"].size == BASE_COUNTS["probes"]
    assert arrays["probe_poses"].shape == (BASE_COUNTS["probes"], 3)
    assert arrays["loops"].size == BASE_COUNTS["loops"]
    assert arrays["loop_positions"].shape == (BASE_COUNTS["loops"], 2)
    assert arrays["passive_loops"].size == BASE_COUNTS["passive_loops"]
    assert int(arrays["wall_unit_count"]) == BASE_COUNTS["wall_units"]
    assert np.all(np.isfinite(arrays["probe_poses"]))
    assert np.all(np.isfinite(arrays["loop_positions"]))
    assert np.all(np.isfinite(arrays["turns"][np.isfinite(arrays["turns"])]))


def test_the_written_leaf_count_is_the_base_revisions(entry):
    _path, opened = entry
    assert len(_written_counts(opened)) == BASE_COUNTS["authored_leaves"]


def test_a_perturbed_coil_turn_count_fails_the_identity_comparison(
    authored, entry, tmp_path
):
    _path, clean = entry
    reference = _digests(_consumed_arrays(clean, authored.drives))

    perturbed_path = tmp_path / "perturbed"
    perturbed = write_and_reopen(authored, perturbed_path)
    uri = f"imas:hdf5?path={perturbed_path}"
    database = open_db_entry(uri, "a", dd_version=DD_VERSION)
    try:
        pf_active = database.get("pf_active")
        element = pf_active.coil[0].element[0]
        element.turns_with_sign = float(element.turns_with_sign) + 1.0
        database.put(pf_active)
    finally:
        database.close()

    reopened = open_db_entry(uri, "r", dd_version=DD_VERSION)
    try:
        perturbed_ids = {name: reopened.get(name) for name in DESCRIPTION_IDS}
    finally:
        reopened.close()

    after = _digests(_consumed_arrays(perturbed_ids, authored.drives))
    assert after["turns"] != reference["turns"]
    assert _combined(after) != BASE_COMBINED["consumed"]
    # The perturbation reached the coil column the solve consumes and nothing
    # else about the description moved with it.
    assert after["probe_poses"] == reference["probe_poses"]
    assert after["wall_unit_0_radius"] == reference["wall_unit_0_radius"]