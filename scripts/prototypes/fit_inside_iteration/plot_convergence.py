"""Draw the per-pass convergence trace of each stored case.

Two panels share the pass axis: the applied flux update relative to the
axis-to-boundary span on a logarithmic scale, and the row misfit. The update
panel marks the convergence tolerance as a dotted neutral line, so a walk that
reached it is read directly. A case is one colour in both panels, and the
colour keeps its meaning wherever the case appears in the record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = "data-ink"
COLOURS = {"mastu": "#2f6fb0", "tcv": "#2e8b57", "iter-stored": "#7a4fa3"}
LABELS = {"mastu": "MAST-U 45272", "tcv": "TCV workshop", "iter-stored": "ITER 135013"}
TOLERANCE = 1.0e-10


def _save(figure, output: Path) -> None:
    """Write the figure, refusing text that leaves the canvas or overlaps."""
    figure.tight_layout()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    texts = [
        artist
        for artist in figure.findobj(match=plt.Text)
        if artist.get_visible() and artist.get_text().strip()
    ]
    problems = []
    boxes = []
    for artist in texts:
        box = artist.get_window_extent(renderer=renderer)
        boxes.append((artist.get_text(), box))
        if (
            box.x0 < canvas.x0
            or box.y0 < canvas.y0
            or box.x1 > canvas.x1
            or box.y1 > canvas.y1
        ):
            problems.append(f"outside canvas: {artist.get_text()!r}")
    for first in range(len(boxes)):
        for second in range(first + 1, len(boxes)):
            one, other = boxes[first][1], boxes[second][1]
            overlap_x = min(one.x1, other.x1) - max(one.x0, other.x0)
            overlap_y = min(one.y1, other.y1) - max(one.y0, other.y0)
            if overlap_x > 1.0 and overlap_y > 1.0:
                problems.append(
                    f"overlap: {boxes[first][0]!r} and {boxes[second][0]!r}"
                )
    if problems:
        raise SystemExit("figure refused:\n  " + "\n  ".join(problems))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)


def _load(root: Path, case: str) -> dict | None:
    path = root / case / f"{case}-result.json"
    return json.loads(path.read_text()) if path.exists() else None


def draw(root: Path, output: Path, cases: list[str], title: str) -> None:
    plt.style.use(STYLE)
    figure, (update_axis, misfit_axis) = plt.subplots(
        1, 2, figsize=(14, 7.2), sharex=True
    )
    for case in cases:
        row = _load(root, case)
        if not row or row.get("construction") == "failed":
            continue
        updates = row.get("pass_flux_update") or []
        misfits = row.get("pass_misfit") or []
        if not updates:
            continue
        passes = list(range(1, len(updates) + 1))
        colour = COLOURS.get(case, "#444444")
        update_axis.semilogy(passes, updates, color=colour, linewidth=3.0)
        misfit_axis.plot(
            passes[: len(misfits)],
            misfits,
            color=colour,
            linewidth=3.0,
        )
        last = len(updates)
        update_axis.annotate(
            LABELS.get(case, case),
            xy=(passes[-1], updates[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            color=colour,
            fontsize=14,
            va="center",
        )
        misfit_axis.annotate(
            LABELS.get(case, case),
            xy=(passes[min(last, len(misfits)) - 1], misfits[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            color=colour,
            fontsize=14,
            va="center",
        )
    update_axis.axhline(
        TOLERANCE,
        color="#7a7a7a",
        linestyle=":",
        linewidth=1.2,
    )
    update_axis.annotate(
        "tolerance 1e-10",
        xy=(1, TOLERANCE),
        xytext=(0, 6),
        textcoords="offset points",
        color="#7a7a7a",
        fontsize=14,
    )
    update_axis.set_xlabel("pass")
    update_axis.set_ylabel("flux update / span")
    misfit_axis.set_xlabel("pass")
    misfit_axis.set_ylabel("row misfit")
    update_axis.set_xlim(left=0, right=update_axis.get_xlim()[1] * 1.18)
    misfit_axis.set_xlim(left=0, right=misfit_axis.get_xlim()[1] * 1.18)
    for axis in (update_axis, misfit_axis):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for axis in (update_axis, misfit_axis):
        for label in axis.get_xticklabels() + axis.get_yticklabels():
            label.set_fontsize(14)
        axis.xaxis.label.set_size(16)
        axis.yaxis.label.set_size(16)
    figure.tight_layout()
    _save(figure, output)
    print(f"WROTE {output} title={title}")
    plt.close(figure)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--figures", required=True)
    args = parser.parse_args(argv)
    root = Path(args.output_root)
    figures = Path(args.figures)
    draw(
        root,
        figures / "stored-cases-convergence.svg",
        ["mastu", "tcv", "iter-stored"],
        "stored cases",
    )
    draw(
        root,
        figures / "solovev-convergence.svg",
        ["solovev"],
        "Solovev known state",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
