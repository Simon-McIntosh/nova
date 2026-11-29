"""Run the pass-count measurements sequentially, one case per process.

Each entry of :data:`PLAN` names a case, the pass budget it is given and the
mixing knobs to compare, in the order they are worth having. A case runs in its
own process because a process that has already run one case has compiled a large
set of programs, and the host backend then fails to materialise another; the
order is chosen so an allocation that ends early has still produced the arms the
record cannot do without.

A case that fails is recorded and the next one runs. A case whose build does not
finish inside the allocation produces no row, and the record says so rather than
inferring a pass count from an earlier cold build.

    python measure_case_sweeps.py --output <root> [--only case[,case]]
                                  [--arms case/label[,case/label]]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

REPOSITORY = Path(__file__).resolve().parents[3]

SETTLED = {"mixing_fraction_late": 1.0, "mixing_switch": 0.05}

PLAN = (
    (
        "solovev",
        170,
        {
            "default": {"java": 10},
            "frac0.25": {"mixing_fraction": 0.25},
            "late1.0": dict(SETTLED),
            "depth6": {"history_depth": 6},
            "depth1": {"history_depth": 1},
            "ridge0": {"mixing_ridge": 0.0},
            "frac1.0": {"mixing_fraction": 1.0},
        },
    ),
    (
        "mastu",
        96,
        {"default": {"java": 6}, "late1.0": dict(SETTLED)},
    ),
    (
        "iter-stored",
        96,
        {"default": {"java": 6}, "late1.0": dict(SETTLED)},
    ),
)


def run_case(name: str, passes: int, knobs: dict, root: Path) -> dict:
    command = [
        sys.executable,
        "-m",
        "scripts.prototypes.fit_inside_iteration.convergence_rate",
        "--cases",
        name,
        "--output",
        str(root / name),
        "--passes",
        str(passes),
        "--verbose",
        "--knobs",
        json.dumps(knobs),
    ]
    started = perf_counter()
    status = subprocess.run(command, cwd=REPOSITORY, check=False).returncode
    return dict(
        case=name,
        passes=passes,
        status=status,
        wall_seconds=perf_counter() - started,
        output=str(root / name),
        knobs=list(knobs),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--arms", default="")
    args = parser.parse_args(argv)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    wanted = {item for item in args.only.split(",") if item}
    arms = {item for item in args.arms.split(",") if item}
    summary = []
    for name, passes, knobs in PLAN:
        if wanted and name not in wanted:
            continue
        if arms:
            knobs = {
                label: knob
                for label, knob in knobs.items()
                if f"{name}/{label}" in arms
            }
        print(
            f"DRIVER_START case={name} passes={passes} knobs={list(knobs)}", flush=True
        )
        try:
            row = run_case(name, passes, knobs, root)
        except Exception as error:  # noqa: BLE001 - a broken case is a record, not a crash
            row = dict(case=name, error=f"{type(error).__name__}: {error}")
        summary.append(row)
        print("DRIVER_END " + json.dumps(row), flush=True)
    (root / "driver-summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
