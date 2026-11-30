"""Draw the cold-build phase split before and after the axis-rule repair.

    python make_figure.py <before-log> <after-log> <device-log> <output.svg>

Left panel: the wall inside each instrumented phase of one cold arm, taken from
two arms of the same driver on the same device, so the only difference between
the two bars is the revision under test. Right panel: what one pair costs the
packed kernel before and after the rule repair, at two pair counts, with the
axis rule the pairs sit on named in the caption.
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

PHASE = re.compile(r"^PHASE ([a-z_.]+) calls=(\d+) total_s=([\d.]+)", re.M)
BATCH = re.compile(
    r"SOLVE_BATCH name=(?P<name>\S+) .*?tiles=(?P<tiles>\d+) s=(?P<seconds>[\d.]+)"
)
COST = re.compile(
    r"^NEARRULE pairs=(\d+) near=(\d+) corners=(\d+) bitwise=(\w+) "
    r"max_abs=(\S+) max_rel=(\S+) device_us_per_pair=([\d.]+)",
    re.M,
)


def read_phases(path: Path) -> dict[str, float]:
    """Return each instrumented phase's total wall in seconds.

    An arm its own bound cut short never reaches the phase summary, so its
    per-batch lines are summed instead.  Where an arm prints both, the two
    agree to 0.1 percent.
    """
    text = path.read_text(errors="replace")
    phases = {name: float(seconds) for name, _calls, seconds in PHASE.findall(text)}
    summed: dict[str, float] = {}
    for match in BATCH.finditer(text):
        key = f"{match['name']}.solve"
        summed[key] = summed.get(key, 0.0) + float(match["seconds"])
    for key, seconds in summed.items():
        phases.setdefault(key, seconds)
    return phases


def build_split(path: Path) -> dict[str, float]:
    """Return the two solve phases that carry the cold pre-fit build."""
    phases = read_phases(path)
    return {
        "plasma grid solve": phases["plasmagrid.solve"],
        "wall solve": phases["plasmawall.solve"],
    }


def read_costs(path: Path) -> list[dict]:
    """Return one row per kernel timing, in log order (an arm, then its pairs)."""
    return [
        {
            "pairs": int(pairs),
            "near": int(near),
            "corners": int(corners),
            "bitwise": bitwise == "True",
            "us_per_pair": float(per_pair),
        }
        for pairs, near, corners, bitwise, _a, _r, per_pair in COST.findall(
            path.read_text(errors="replace")
        )
    ]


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
    device_log, output = Path(argv[3]), Path(argv[4])
    plt.style.use(str(STYLE))
    before = build_split(before_log)
    after = build_split(after_log)
    if not same_device(before_log, after_log):
        raise SystemExit("the two arms were not measured on the same node and platform")

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": (1.15, 1.0)}
    )

    phases = list(before)
    position = np.arange(len(phases))
    height = 0.34
    left.barh(
        position + height / 2 + 0.01,
        [before[name] / 60.0 for name in phases],
        height=height,
        color=POPULATION,
        label="before repair",
    )
    left.barh(
        position - height / 2 - 0.01,
        [after[name] / 60.0 for name in phases],
        height=height,
        color=SUBJECT,
        label="after repair",
    )
    left.set_yticks(position, phases)
    left.set_xlabel("wall [min]")
    highest = max(max(before.values()), max(after.values())) / 60.0
    for index, name in enumerate(phases):
        for offset, values, colour in (
            (height / 2 + 0.01, before, POPULATION),
            (-height / 2 - 0.01, after, SUBJECT),
        ):
            left.text(
                values[name] / 60.0 + 0.015 * highest,
                index + offset,
                f"{values[name] / 60.0:.1f}",
                va="center",
                fontsize=13,
                color=colour,
            )
    left.set_xlim(0, 1.3 * highest)
    left.legend(frameon=False, loc="upper right")

    costs = read_costs(device_log)
    counts = sorted({row["pairs"] for row in costs})
    halves = [[row for row in costs if row["pairs"] == count] for count in counts]
    x = np.arange(len(counts))
    width = 0.34
    for arm, colour, name, shift in (
        (0, POPULATION, "before repair", -width / 2),
        (1, SUBJECT, "after repair", width / 2),
    ):
        values = [rows[arm]["us_per_pair"] for rows in halves]
        right.bar(x + shift, values, width=width, color=colour, label=name)
        for index, value in enumerate(values):
            right.text(
                index + shift,
                value + 0.03 * max(row["us_per_pair"] for row in costs),
                f"{value:.1f}",
                ha="center",
                fontsize=13,
                color=colour,
            )
    right.set_xticks(
        x,
        [
            f"{count:,} pairs\n{rows[0]['near']} near"
            for count, rows in zip(counts, halves, strict=True)
        ],
    )
    right.set_ylabel("one pair [µs]")
    right.set_ylim(0, 1.2 * max(row["us_per_pair"] for row in costs))
    right.legend(frameon=False, loc="upper right")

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
        f"costs={[row['us_per_pair'] for row in costs]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
