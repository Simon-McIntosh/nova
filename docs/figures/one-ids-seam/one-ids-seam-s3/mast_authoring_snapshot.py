"""Snapshot the MAST description arrays the forward solve consumes.

The snapshot is taken twice: once from authoring read at the pre-move module
names (``--layout base``) and once from the ingest member (``--layout head``).
Each run authors the reference shot's description, writes it to an IMAS entry
once, and reads it back through nova's generic readers, so the two payloads
answer one question: does moving the authoring change any array a solve reads?

``--root`` selects the tree whose modules are imported, so the same script can
measure a base revision extracted elsewhere without either layout's module path
appearing in the tree being measured.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REFERENCE_SHOT = 21978
"""The MAST shot the seam record names as its reference."""

LAYOUTS = {
    "base": {
        "authoring": "nova.imas.mast_geometry",
        "registry": "nova.catalog.mast_geometry",
        "reader": "nova.imas.mast_solve_inputs",
    },
    "head": {
        "authoring": "nova_ingest.mast_description",
        "registry": "nova_ingest.mast_catalog_geometry",
        "reader": "nova.imas.solve_inputs",
    },
}
"""The module that plays each part in each layout, named only here."""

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
    """Every leaf the dictionary carries, keyed by a path an occurrence ordinal.

    The dictionary's own traversal names a path without its array index, so two
    coils share ``coil/name``.  The ordinal makes each occurrence's key unique
    while keeping it stable under repeated runs of the same authoring.
    """

    import imas.util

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


def _consumed_arrays(
    authoring: Any,
    reader: Any,
    bundle: Any,
    opened: dict[str, Any],
) -> dict[str, Any]:
    """The arrays a forward solve reads out of the written entry."""

    machine = reader.describe_machine(
        opened, dd_version=authoring.DD_VERSION, drives=bundle.drives
    )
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

    from nova.equilibrium.wall_mask import wall_units_from_ids

    units = wall_units_from_ids(opened["wall"])
    arrays["wall_unit_count"] = np.asarray(len(units))
    for index, unit in enumerate(units):
        arrays[f"wall_unit_{index}_radius"] = np.asarray(unit.r, dtype=float)
        arrays[f"wall_unit_{index}_height"] = np.asarray(unit.z, dtype=float)
    return arrays


def _resolve(layout: str, root: Path) -> dict[str, Any]:
    """Import each layout's modules and prove they came from the tree asked for."""

    names = LAYOUTS[layout]
    modules = {
        part: importlib.import_module(name) for part, name in names.items()
    }
    for part, module in modules.items():
        origin = Path(module.__file__).resolve()
        if root not in origin.parents:
            raise SystemExit(
                f"{layout} {part} module resolved to {origin}, outside {root}; "
                "the layout would silently measure a different tree"
            )
    return modules


def snapshot(layout: str, root: Path) -> dict[str, Any]:
    """Author the reference shot, write it once and digest what a solve reads."""

    modules = _resolve(layout, root)
    authoring = modules["authoring"]
    registry_module = modules["registry"]
    reader = modules["reader"]

    registry = registry_module.MachineGeometryRegistry.default()
    ranges = authoring.artifact_shot_ranges(registry)
    bundle = authoring.author_refined_ids(
        registry.select(REFERENCE_SHOT),
        first_shot=min(row.first_shot for row in ranges),
        last_shot=max(row.last_shot for row in ranges),
    )
    with tempfile.TemporaryDirectory() as work:
        opened = authoring.write_and_reopen(bundle, Path(work) / "description")
        consumed = _consumed_arrays(authoring, reader, bundle, opened)

    written: dict[str, Any] = {}
    for name in DESCRIPTION_IDS:
        for path, value in _ids_leaves(opened[name]).items():
            written[f"{name}/{path}"] = value
    authored: dict[str, Any] = {}
    for name in DESCRIPTION_IDS:
        for path, value in _ids_leaves(bundle.ids[name]).items():
            authored[f"{name}/{path}"] = value

    digests = {
        "written": {key: _digest(value) for key, value in written.items()},
        "authored": {key: _digest(value) for key, value in authored.items()},
        "consumed": {key: _digest(value) for key, value in consumed.items()},
    }
    combined = {}
    for group in ("written", "authored", "consumed"):
        combined[group] = hashlib.sha256(
            "".join(
                f"{key}={digests[group][key]}\n" for key in sorted(digests[group])
            ).encode()
        ).hexdigest()
    return {
        "layout": layout,
        "shot": REFERENCE_SHOT,
        "dd_version": authoring.DD_VERSION,
        "modules": {
            part: str(Path(module.__file__).resolve())
            for part, module in modules.items()
        },
        "counts": {
            "written_leaves": len(digests["written"]),
            "authored_leaves": len(digests["authored"]),
            "consumed_arrays": len(digests["consumed"]),
            "coils": consumed["coils"].size,
            "probes": consumed["probes"].size,
            "loops": consumed["loops"].size,
            "passive_loops": consumed["passive_loops"].size,
            "wall_units": int(consumed["wall_unit_count"]),
        },
        "combined": combined,
        "digests": digests,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=tuple(LAYOUTS), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", default=".", type=Path)
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "packages" / "nova-ingest"))
    sys.path.insert(0, str(root))
    payload = snapshot(args.layout, root)
    args.out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    combined = payload["combined"]
    print(
        f"layout={args.layout} shot={payload['shot']} "
        f"written={combined['written']} authored={combined['authored']} "
        f"consumed={combined['consumed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())