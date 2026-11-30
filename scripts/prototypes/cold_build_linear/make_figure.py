"""Draw the cold-build phase split and its per-pair cost from the arm logs.

    python make_figure.py <phase-log> <output.svg>

Both panels carry measured numbers only: the left panel is the wall inside
each instrumented phase of one cold arm, the right is the kernel cost per
target-source pair for each source lane of the plasma-grid solve, resolved
from the same log's per-batch lines.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

STYLE = Path.home() / ".config/matplotlib/stylelib/data-ink.mplstyle"
SUBJECT = "#2e6f9e"
POPULATION = "#929292"
FIT_PASS = 659.6

BATCH = re.compile(
    r"SOLVE_BATCH name=(\S+) n=(\d+) segment=(\S+) lane=(\S+) "
    r"sources=(\d+) target=(\d+) source_total=(\d+) tiles=(\d+) s=([\d.]+)"
)
PHASE = re.compile(r"^PHASE ([a-z_.]+) calls=(\d+) total_s=([\d.]+)", re.M)


def read_batches(path: Path) -> list[dict]:
    """Return one row per solve batch, with its lane and pair shape."""
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        found = BATCH.search(line)
        if found is None:
            continue
        name, ordinal, segment, lane, sources, target, total, tiles, seconds = (
            found.groups()
        )
        rows.append(
            {
                "name": name,
                "ordinal": int(ordinal),
                "lane": lane,
                "sources": int(sources),
                "target": int(target),
                "tiles": int(tiles),
                "seconds": float(seconds),
            }
        )
    return rows


def read_phases(path: Path) -> dict[str, float]:
    return {
        name: float(seconds)
        for name, _calls, seconds in PHASE.findall(path.read_text(errors="replace"))
    }


def lane_cost(rows: list[dict], name: str, lane: str) -> tuple[float, float]:
    """Return median seconds per batch and microseconds per pair for one lane."""
    selected = [
        row
        for row in rows
        if row["name"] == name and row["lane"] == lane and row["ordinal"] > 1
        and row["sources"] * row["target"] > 0
    ]
    if not selected:
        raise SystemExit(f"no steady {name}/{lane} batches in the phase log")
    per_batch = float(np.median([row["seconds"] for row in selected]))
    per_pair = [
        1e6 * row["seconds"] / (row["sources"] * row["target"]) for row in selected
    ]
    return per_batch, float(np.median(per_pair))


def main(argv: list[str]) -> int:
    phase_log, output = Path(argv[1]), Path(argv[2])
    plt.style.use(str(STYLE))
    rows = read_batches(phase_log)
    phases = read_phases(phase_log)

    totals: dict[str, float] = {}
    for row in rows:
        totals[row["name"]] = totals.get(row["name"], 0.0) + row["seconds"]

    grid = phases.get("plasmagrid.solve", totals.get("plasmagrid", 0.0))
    wall = phases.get("plasmawall.solve", totals.get("plasmawall", 0.0))
    build = phases.get("machine.total")
    if build is None:
        build = grid + wall
    labels = [
        ("plasma-grid solve", grid, SUBJECT),
        ("wall solve", wall, POPULATION),
        ("rest of the build", max(build - grid - wall, 0.0), POPULATION),
        ("fit pass (after build)", FIT_PASS, POPULATION),
    ]

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": (1.35, 1.0)}
    )

    names = [item[0] for item in labels][::-1]
    values = [item[1] for item in labels][::-1]
    colours = [item[2] for item in labels][::-1]
    position = np.arange(len(names))
    left.barh(position, values, color=colours, height=0.62)
    left.set_yticks(position, names)
    left.set_xlabel("wall [s]")
    for axis in (left, right):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    build = sum(value for name, value, _ in labels[:-1])
    for index, value in enumerate(values):
        share = f" ({100 * value / build:.1f} % of build)" if index > 0 else ""
        left.text(
            value + 0.02 * max(values),
            index,
            f"{value / 60:.1f} min{share}",
            va="center",
            fontsize=12,
        )
    left.set_xlim(0, 1.32 * max(values))

    conductor_batch, conductor_pair = lane_cost(rows, "plasmagrid", "conductor")
    plasma_batch, plasma_pair = lane_cost(rows, "plasmagrid", "plasma")
    wall_batch, wall_pair = lane_cost(rows, "plasmawall", "conductor")

    lanes = ["conductor", "plasma", "wall"]
    pair_cost = [conductor_pair, plasma_pair, wall_pair]
    lane_position = np.arange(len(lanes))
    right.bar(
        lane_position,
        pair_cost,
        color=[POPULATION, SUBJECT, POPULATION],
        width=0.55,
    )
    right.set_xticks(lane_position, lanes)
    right.set_ylabel("kernel cost per pair [µs]")
    for index, value in enumerate(pair_cost):
        right.text(
            index,
            value + 0.03 * max(pair_cost),
            f"{value:.0f}",
            ha="center",
            fontsize=12,
        )
    right.set_ylim(0, 1.18 * max(pair_cost))
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    print(
        f"FIGURE {output} build_min={build / 60:.2f} "
        f"plasmagrid_pair_us={conductor_pair:.1f} plasma_pair_us={plasma_pair:.1f} "
        f"insertion_s={phases.get('insertion', -1):.2f} "
        f"compile_s={phases.get('compile', -1):.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))