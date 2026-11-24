"""Snapshot the DIII-D machine-description arrays the forward solve consumes.

The snapshot is taken from the authoring bundle rather than from a written
entry, so the same revision of the authoring produces the same bytes and two
revisions can be compared leaf by leaf. ``--layout`` selects the import names
of the tree being measured: ``base`` reads the pre-move nova modules, ``head``
reads the ingest member.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _modules(layout: str):
    """Resolve each layout's authoring modules without naming them statically.

    The prototype measures two revisions of the same authoring by module name,
    so a static import would leave one side's path in the tree being measured.
    """

    package = {"base": "nova.imas", "head": "nova_ingest"}[layout]
    return tuple(
        importlib.import_module(f"{package}.{name}")
        for name in ("diiid_description", "diiid_machine_ids", "diiid_passive")
    )


def _leaf_bytes(value: Any) -> bytes:
    array = np.asarray(value)
    if array.dtype == object:
        return repr(value).encode()
    array = np.ascontiguousarray(array)
    return b"|".join(
        (
            str(array.dtype).encode(),
            repr(array.shape).encode(),
            array.tobytes(),
        )
    )


def snapshot(layout: str) -> dict[str, str]:
    """Return one digest per authored leaf, keyed by a stable dot path."""

    diiid_description, diiid_machine_ids, diiid_passive = _modules(layout)
    bundle = diiid_machine_ids.build_diiid_machine_ids()
    digests: dict[str, str] = {}

    for ids_name, leaves in diiid_machine_ids.machine_ids_snapshot(bundle.ids).items():
        for leaf, value in leaves.items():
            digests[f"{ids_name}.{leaf}"] = hashlib.sha256(
                _leaf_bytes(value)
            ).hexdigest()

    corrected = copy.deepcopy(bundle.ids["pf_active"])
    original_turns = diiid_description.correct_f_coil_bulk_element_turns(corrected)
    for name, turns in original_turns.items():
        digests[f"corrected_turns.{name}"] = hashlib.sha256(
            _leaf_bytes(turns)
        ).hexdigest()
    for coil in corrected.coil:
        for index, element in enumerate(coil.element):
            digests[f"corrected.{coil.name}.{index}.turns_with_sign"] = (
                hashlib.sha256(_leaf_bytes(float(element.turns_with_sign))).hexdigest()
            )

    passive = diiid_passive.build_description()
    for index, loop in enumerate(passive.loops):
        outline = np.asarray(loop.outline_rz_m, dtype=float)
        digests[f"passive.{index}.outline"] = hashlib.sha256(
            _leaf_bytes(outline)
        ).hexdigest()
        digests[f"passive.{index}.resistance_ohm"] = hashlib.sha256(
            _leaf_bytes(float(loop.resistance_ohm))
        ).hexdigest()
    digests["passive.self_inductance_operator"] = hashlib.sha256(
        _leaf_bytes(passive.self_inductance_operator_wb_per_a)
    ).hexdigest()
    digests["passive.loop_count"] = hashlib.sha256(
        _leaf_bytes(len(passive.loops))
    ).hexdigest()
    return digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("base", "head"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", default=".", type=Path)
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "packages" / "nova-ingest"))
    sys.path.insert(0, str(root))
    digests = snapshot(args.layout)
    payload = {
        "layout": args.layout,
        "leaves": len(digests),
        "combined": hashlib.sha256(
            "".join(f"{key}={digests[key]}\n" for key in sorted(digests)).encode()
        ).hexdigest(),
        "digests": digests,
    }
    args.out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"layout={args.layout} leaves={payload['leaves']} combined={payload['combined']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())