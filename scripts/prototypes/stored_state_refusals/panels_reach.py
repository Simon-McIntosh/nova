"""Draw the reach sequence's terminal states as poloidal flux-contour panels.

Each arm of ``run_reach_sequence.py`` stores its terminal flux and the axis its
own record kept. This walks one output directory, hands every arm to
``redraw_panels.draw_arms``, and writes one SVG per arm, so all fifteen share
one drawing path, one level-array rule and one caption vocabulary with the
stored-state panels that precede it.

    panels_reach.py <output directory> <figures directory>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for entry in (str(ROOT), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import redraw_panels  # noqa: E402


def arms_from(output: Path) -> list[tuple[str, dict]]:
    """Return every arm with a stored terminal flux, keyed by its label."""
    summary = json.loads((output / "measurement.json").read_text())
    arms = []
    for label, arm in summary["arms"].items():
        if not arm.get("terminal_flux"):
            continue
        recorded = (arm.get("axis") or {}).get("magnetic_axis")
        arms.append((label, dict(arm, recorded_axis=recorded)))
    return arms


def main() -> None:
    output = Path(sys.argv[1]).resolve()
    figures = Path(sys.argv[2]).resolve()
    figures.mkdir(parents=True, exist_ok=True)
    scratch = output.parent / "panel-scratch"
    os.environ.setdefault("NOVA_EFIT_COMPARISON_OUTPUT", str(scratch))
    os.environ.setdefault("NOVA_EFIT_COMPARISON_FIGURES", str(scratch))
    arms = arms_from(output)
    print("ARMS", len(arms), flush=True)
    redraw_panels.draw_arms(output, arms, destination_root=figures)


if __name__ == "__main__":
    main()