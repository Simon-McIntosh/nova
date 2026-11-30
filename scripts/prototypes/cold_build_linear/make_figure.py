"""Draw the cold-build phase split before and after, and the row-selection lever.

    python make_figure.py <before-log> <after-log> <row-log> <output.svg>

Left panel: the wall inside each instrumented phase of one cold arm, taken from
two arms of the same driver on the same device, so the only difference between
the two bars is the revision under test. Right panel: the cost of one exact
section tile when the packed kernel is asked for all nine moment rows or for
the rows one lane actually reads, resolved from the kernel timing log.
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

BATCH = re.compile(
    r"SOLVE_BATCH name=(\S+) n=(\d+) segment=(\S+) lane=(\S+) "
    r"sources=(\d+) target=(\d+) source_total=(\d+) tiles=(\d+) s=([\d.]+)"
)
PHASE = re.compile(r"^PHASE ([a-z_.]+) calls=(\d+) total_s=([\d.]+)", re.M)
TIME = re.compile(r"^TIME (near|far) (nine|flux|conductor) seconds=([\d.]+)", re.M)


def read_batches(path: Path) -> list[dict]:
    """Return one row per solve batch, with its lane and pair shape."""
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        found = BATCH.search(line)
        if found is None:
            continue
        name, ordinal, _segment, lane, sources, target, _total, tiles, seconds = (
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
    """Return each instrumented phase's total wall in seconds."""
    return {
        name: float(seconds)
        for name, _calls, seconds in PHASE.findall(path.read_text(errors="replace"))
    }


def build_split(path: Path) -> dict[str, float]:
    """Return the solution phases that make up the cold pre-fit build."""
    rows = read_batches(path)
    phases = read_phases(path)
    totals: dict[str, float] = {}
    for row in rows:
        totals[row["name"]] = totals.get(row["name"], 0.0) + row["seconds"]
    grid = phases.get("plasmagrid.solve", totals.get("plasmagrid", 0.0))
    wall = phases.get("plasmawall.solve", totals.get("plasmawall", 0.0))
    build = phases.get("machine.total")
    if build is None:
        build = grid + wall
    return {
        "plasma-grid solve": grid,
        "wall solve": wall,
        "rest of the build": max(build - grid - wall, 0.0),
    }


def same_device(before: Path, after: Path) -> bool:
    """Return whether two arm logs were measured on the same node and platform."""

    def header(path: Path) -> tuple[str, str]:
        text = path.read_text(errors="replace")
        node = re.search(r"node=(\S+)", text)
        platforms = re.search(r"platforms=(\S+)", text)
        return (
            node.group(1) if node else "",
            platforms.group(1) if platforms else "",
        )

    return header(before) == header(after)


def main(argv: list[str]) -> int:
    before_log, after_log = Path(argv[1]), Path(argv[2])
    row_log, output = Path(argv[3]), Path(argv[4])
    plt.style.use(str(STYLE))
    before = build_split(before_log)
    after = build_split(after_log)
    if not same_device(before_log, after_log):
        raise SystemExit("the two arms were not measured on the same node and platform")

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": (1.25, 1.0)}
    )

    phases = list(before)
    position = np.arange(len(phases))
    height = 0.36
    left.barh(
        position + height / 0.8,
        [before[name] for name in phases],
        height=height,
        color=POPULATION,
        label="all nine rows",
    )
    left.barh(
        position - height / 0.8,
        [after[name] for name in phases],
        height=height,
        color=SUBJECT,
        label="rows each lane reads",
    )
    left.set_yticks(position, phases)
    left.set_xlabel("wall [s]")
    highest = max(max(before.values()), max(after.values()))
    for index, name in enumerate(phases):
        for offset, values, colour in (
            (height / 0.8, before, POPULATION),
            (-height / 0.8, after, SUBJECT),
        ):
            left.text(
                values[name] + 0.012 * highest,
                index + offset,
                f"{values[name] / 60:.1f} min",
                va="center",
                fontsize=13,
                color=colour,
            )
    left.set_xlim(0, 1.28 * highest)
    left.legend(frameon=False, loc="upper right")

    times: dict[tuple[str, str], float] = {}
    for distance, request, seconds in TIME.findall(row_log.read_text(errors="replace")):
        times[distance, request] = 1000.0 * float(seconds)
    requests = ["nine", "flux", "conductor"]
    names = ["all nine rows", "flux rows", "Psi, Br, Bz"]
    x = np.arange(len(requests))
    width = 0.34
    near = [times.get(("near", request), 0.0) for request in requests]
    far = [times.get(("far", request), 0.0) for request in requests]
    right.bar(x - width / 2, near, width=width, color=SUBJECT, label="near")
    right.bar(x + width / 2, far, width=width, color=POPULATION, label="far")
    right.set_xticks(x, names)
    right.set_ylabel("one tile [ms]")
    right.legend(frameon=False, loc="upper right")
    ceiling = max(near + far)
    for index, value in enumerate(near):
        right.text(
            index - width / 2,
            value + 0.03 * ceiling,
            f"{value:.0f}",
            ha="center",
            fontsize=13,
            color=SUBJECT,
        )
    for index, value in enumerate(far):
        right.text(
            index + width / 2,
            value + 0.03 * ceiling,
            f"{value:.0f}",
            ha="center",
            fontsize=13,
            color=POPULATION,
        )
    right.set_ylim(0, 1.15 * ceiling)

    for axis in (left, right):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    print(
        f"FIGURE {output} "
        f"before_min={sum(before.values()) / 60:.2f} "
        f"after_min={sum(after.values()) / 60:.2f} "
        f"near_nine_ms={times.get(('near', 'nine'), -1):.1f} "
        f"far_conductor_ms={times.get(('far', 'conductor'), -1):.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
