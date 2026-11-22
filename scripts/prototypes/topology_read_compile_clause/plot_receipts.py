"""Draw the read's cache receipts beside the clause's three bounds.

usage: plot_receipts.py RECEIPT_DIRECTORY OUTPUT_SVG CELLS...

RECEIPT_DIRECTORY holds ``fill/<cells>.json``, ``load/<cells>.json`` and
``control/<cells>.json`` as the H200 payload wrote them. Each panel compares
the cold compile with the cached load at one cell count, so a bound is read
against the number a lane run actually pays.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SECOND_BOUND = 60.0
EXECUTABLE_BOUND = 50_000_000
MEMORY_BOUND = 64 * 2**30

COLD = "#929292"
WARM = "#2f6fb5"
LIMIT = "#555555"

plt.style.use("data-ink")


def receipt(directory: Path, role: str, cells: int) -> dict:
    return json.loads((directory / role / f"{cells}.json").read_text())


def main() -> int:
    directory = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    counts = [int(value) for value in sys.argv[3:]]

    fills = [receipt(directory, "fill", cells) for cells in counts]
    loads = [receipt(directory, "load", cells) for cells in counts]

    figure, axes = plt.subplots(1, 3, figsize=(14, 7.2))
    positions = list(range(len(counts)))
    width = 0.36

    cold_seconds = [row["compile_seconds"] for row in fills]
    warm_seconds = [row["first_call_seconds"] for row in loads]
    cold_files = [row["executable_bytes"] / 1e6 for row in fills]
    warm_files = [row["executable_bytes"] / 1e6 for row in loads]

    axes[0].bar(
        [x - width / 2 for x in positions],
        cold_seconds,
        width,
        color=COLD,
        label="cold compile",
    )
    axes[0].bar(
        [x + width / 2 for x in positions],
        warm_seconds,
        width,
        color=WARM,
        label="cached first call",
    )
    axes[0].axhline(SECOND_BOUND, color=LIMIT, linestyle=":", linewidth=1.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("wall [s]")

    axes[1].bar([x - width / 2 for x in positions], cold_files, width, color=COLD)
    axes[1].bar([x + width / 2 for x in positions], warm_files, width, color=WARM)
    axes[1].axhline(EXECUTABLE_BOUND / 1e6, color=LIMIT, linestyle=":", linewidth=1.2)
    axes[1].set_ylabel("executable [MB]")

    cold_memory = [row["first_call_peak_rss_bytes"] / 2**30 for row in fills]
    warm_memory = [row["first_call_peak_rss_bytes"] / 2**30 for row in loads]
    axes[2].bar([x - width / 2 for x in positions], cold_memory, width, color=COLD)
    axes[2].bar([x + width / 2 for x in positions], warm_memory, width, color=WARM)
    axes[2].axhline(MEMORY_BOUND / 2**30, color=LIMIT, linestyle=":", linewidth=1.2)
    axes[2].set_ylabel("peak host memory [GB]")

    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels([str(cells) for cells in counts])
        axis.set_xlabel("read cells")
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    axes[0].legend(frameon=False, loc="upper left")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    print(f"WROTE {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
