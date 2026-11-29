"""Draw one panel per case: the flux update each pass laid down, per arm.

Run with the repository environment's interpreter and the measure directory of
the run this figure belongs to::

    python plot-update-trace.py <figure-directory> <measure-directory> [...]

Each arm's JSON holds ``pass_update``, the largest flux change of every pass
divided by the axis-to-boundary span, and ``span`` for the axis label's scale.
The left panel is drawn whether or not the right one has data; a case whose
sweep has not finished simply has no file and no panel.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CANVAS = (14.0, 7.2)
SUBJECT = "#1f6fb4"
COMPARISON = "#8a8a8a"
ARMS = (
    ("default", "half-cycle step", COMPARISON),
    ("late1.0", "whole cycle once settled", SUBJECT),
)
TOLERANCE = 1.0e-10


def _trace(path: Path):
    data = json.loads(path.read_text())
    updates = np.asarray(data["pass_update"], dtype=np.float64)
    keep = updates > 0.0
    return np.flatnonzero(keep), updates[keep], data


def _panel(axis, rows, title):
    peak = 0.0
    for path, name, colour in rows:
        index, update, data = _trace(path)
        peak = max(peak, float(update.max()))
        axis.plot(
            index + 1,
            update,
            color=colour,
            linewidth=3.0 if name == ARMS[1][1] else 2.6,
            label=name,
            zorder=3 if name == ARMS[1][1] else 2,
        )
    axis.set_yscale("log")
    axis.set_xlabel("pass")
    axis.set_ylabel("flux update / span")
    axis.set_title(title, fontsize=14)
    axis.set_ylim(TOLERANCE / 3.0, peak * 3.0)
    axis.axhline(TOLERANCE, color="#8a8a8a", linewidth=1.2, linestyle=":", zorder=1)
    axis.text(
        0.01,
        TOLERANCE * 1.4,
        "tolerance",
        transform=axis.get_yaxis_transform(),
        ha="left",
        va="bottom",
        color="#5a5a5a",
    )
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def main(argv):
    figure = Path(argv[1]).resolve()
    roots = [Path(item).resolve() for item in argv[2:]]
    figure.mkdir(parents=True, exist_ok=True)
    panels = [
        (
            "stored TCV",
            [
                ("stored/tcv/tcv-default.json", ARMS[0][1], ARMS[0][2]),
                ("stored/tcv/tcv-late1.0.json", ARMS[1][1], ARMS[1][2]),
            ],
        ),
        (
            "Solov'ev known state",
            [
                ("solovev/solovev-default.json", ARMS[0][1], ARMS[0][2]),
                ("solovev/solovev-late1.0.json", ARMS[1][1], ARMS[1][2]),
            ],
        ),
    ]
    available = []
    for title, rows in panels:
        present = []
        for path, name, colour in rows:
            for root in roots:
                if (root / path).is_file():
                    present.append((root / path, name, colour))
                    break
        if present:
            available.append((title, present))
    if not available:
        raise SystemExit(f"no arm JSON under {roots}")
    plt.style.use("data-ink")
    fig, axes = plt.subplots(1, len(available), figsize=CANVAS, squeeze=False)
    handles = {}
    for axis, (title, rows) in zip(axes[0], available):
        _panel(axis, rows, title)
        for line in axis.get_lines():
            if line.get_label() in {name for _, name, _ in rows}:
                handles[line.get_label()] = line
    order = [ARMS[0][1], ARMS[1][1]]
    fig.legend(
        [handles[name] for name in order if name in handles],
        [name for name in order if name in handles],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    target = figure / "flux-update-per-pass.svg"
    fig.savefig(target, format="svg")
    fig.savefig(figure / "flux-update-per-pass.png", dpi=200)
    print(target)


if __name__ == "__main__":
    main(sys.argv)
