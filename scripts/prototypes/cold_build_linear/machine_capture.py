"""Capture the stored-case coupling blocks for a bitwise comparison.

The stored case is built exactly as the phase measurement builds it, and the
machine's coupling arrays are written to one ``.npz`` as soon as the machine
returns. Two captures taken at two revisions are compared entry by entry by
:mod:`compare_captures`.

    machine_capture.py <tree> <case> <output>.npz
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1]).resolve()
CASE = sys.argv[2] if len(sys.argv) > 2 else "mastu"
OUT = Path(sys.argv[3]).resolve()

sys.path.insert(0, str(REPO))

FIELDS = (
    "source_current",
    "node",
    "area",
    "source_to_grid",
    "plasma_to_grid",
    "plasma_to_grid_r",
    "plasma_to_grid_z",
    "source_to_sample",
    "plasma_to_sample",
    "plasma_to_sample_r",
    "plasma_to_sample_z",
    "source_to_wall",
    "plasma_to_wall",
    "plasma_to_wall_r",
    "plasma_to_wall_z",
    "radial_field",
    "vertical_field",
)


def capture(machine) -> None:
    blocks = {}
    for name in FIELDS:
        value = getattr(machine, name, None)
        if value is None:
            continue
        if isinstance(value, tuple):
            for index, part in enumerate(value):
                blocks[f"{name}.{index}"] = np.asarray(part, dtype=np.float64)
        else:
            blocks[name] = np.asarray(value, dtype=np.float64)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **blocks)
    print(f"CAPTURE fields={len(blocks)} out={OUT}", flush=True)
    for name, block in sorted(blocks.items()):
        print(f"CAPTURE_FIELD {name} shape={block.shape}", flush=True)


def main() -> int:
    from tests import test_equilibrium_forward_reference as owner

    original = owner.build_machine

    def probe(case, cells, *, passive=True):
        machine = original(case, cells, passive=passive)
        capture(machine)
        raise SystemExit(0)

    owner.build_machine = probe
    driver = REPO / "scripts/prototypes/fit_inside_iteration/run.py"
    sys.argv = [
        str(driver),
        "--cases",
        CASE,
        "--output",
        str(OUT.parent / "driver-output"),
        "--figures",
        str(OUT.parent / "driver-figures"),
        "--max-passes",
        "1",
    ]
    try:
        runpy.run_path(str(driver), run_name="__main__")
    except SystemExit as stop:
        if stop.code not in (None, 0):
            return int(stop.code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
