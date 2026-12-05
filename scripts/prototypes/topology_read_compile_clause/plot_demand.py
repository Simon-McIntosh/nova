"""Draw the compiled read's memory demand against the device that must hold it.

usage: plot_demand.py FILL_LOG_DIRECTORY OUTPUT_PATH CELLS...

The numbers come from the fill logs of one job, not from receipts: a fill whose
program does not fit records no receipt, and its log is the only account of what
the executable asked for. Two XLA lines carry it — the allocator's refusal names
the buffer the program requested, and the rematerialization warning names the
footprint the pass could reach and the one it started from. A cell count whose
log carries no refusal is left out of the panel rather than drawn as a guess.
"""

from __future__ import annotations

import re
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GIB = 2**30

# The device the clause is measured on, and the host bound the clause sets. The
# device figure is the H200's 141 GB of usable memory; anything above it cannot
# be allocated however the program is served.
DEVICE_BYTES = 141 * 10**9
HOST_BOUND_BYTES = 64 * GIB

REQUEST = re.compile(
    r"out of memory trying to allocate [\d.]+[A-Za-z]+ \(rounded to (\d+)\)"
)
REMADE = re.compile(
    r"below [\d.]+GiB \((\d+) bytes\) by rematerialization; only reduced to "
    r"[\d.]+GiB \((\d+) bytes\), down from [\d.]+[A-Za-z]+ \((\d+) bytes\)"
)

COLD = "#929292"
LIMIT = "#555555"
TARGET = "#2f6fb5"

plt.style.use("data-ink")


def demand(log: Path) -> dict[str, int] | None:
    """Read one fill log's memory facts, or None when it never got that far."""
    text = log.read_text()
    requested = REQUEST.search(text)
    if requested is None:
        return None
    facts = {"requested": int(requested.group(1))}
    remade = REMADE.search(text)
    if remade is not None:
        facts["target"] = int(remade.group(1))
        facts["achieved"] = int(remade.group(2))
        facts["original"] = int(remade.group(3))
    return facts


def main() -> int:
    directory = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    counts = [int(value) for value in sys.argv[3:]]

    rows = []
    for cells in counts:
        facts = demand(directory / f"fill-{cells}.log")
        if facts is not None:
            rows.append((cells, facts))
    if not rows:
        print("NO_REFUSAL_IN_ANY_LOG")
        return 1

    figure, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    positions = list(range(len(rows)))
    labels = [str(cells) for cells, _ in rows]

    requested = [facts["requested"] / 1e12 for _, facts in rows]
    axes[0].bar(positions, requested, 0.5, color=COLD, label="buffer requested")
    axes[0].axhline(
        DEVICE_BYTES / 1e12,
        color=LIMIT,
        linestyle=":",
        linewidth=1.2,
        label="H200 device memory, 141 GB",
    )
    axes[0].axhline(
        HOST_BOUND_BYTES / 1e12,
        color=LIMIT,
        linestyle="--",
        linewidth=1.2,
        label="clause host bound, 64 GB",
    )
    for position, value in zip(positions, requested, strict=True):
        axes[0].annotate(
            f"{value:.2f}",
            (position, value),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=14,
        )
    axes[0].set_xticks(positions, labels)
    axes[0].set_xlabel("read cells")
    axes[0].set_ylabel("buffer requested [TB]")
    axes[0].set_ylim(0, max(requested) * 1.25)
    axes[0].legend(frameon=False, fontsize=13, loc="upper left")

    width = 0.36
    achieved = [facts["achieved"] / GIB for _, facts in rows if "achieved" in facts]
    original = [facts["original"] / 1e12 for _, facts in rows if "original" in facts]
    if achieved:
        axes[1].bar(
            [x - width / 2 for x in positions],
            original,
            width,
            color=COLD,
            label="before rematerialization",
        )
        axes[1].bar(
            [x + width / 2 for x in positions],
            [value / 1024 for value in achieved],
            width,
            color=TARGET,
            label="after rematerialization",
        )
        target = rows[0][1]["target"] / 1e12
        axes[1].axhline(
            target,
            color=LIMIT,
            linestyle=":",
            linewidth=1.2,
            label="target rematerialization had to reach",
        )
        axes[1].set_xticks(positions, labels)
        axes[1].set_xlabel("read cells")
        axes[1].set_ylabel("memory XLA plans [TB]")
        axes[1].legend(frameon=False, fontsize=14, loc="upper left")

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=14)

    figure.tight_layout()
    figure.savefig(output)
    print("WROTE %s" % output)
    for cells, facts in rows:
        print(
            "CELLS=%d requested=%.3fTB achieved=%.1fGiB original=%.2fTB"
            % (
                cells,
                facts["requested"] / 1e12,
                facts.get("achieved", 0) / GIB,
                facts.get("original", 0) / 1e12,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
