"""Draw the per-pass convergence trace of each stored case.

Two panels share the pass axis: the applied flux update relative to the
axis-to-boundary span on a logarithmic scale, and the row misfit. The update
panel marks the convergence tolerance as a dotted neutral line, so a walk that
reached it is read directly.

Every visual constant comes from :data:`nova.media.DEFAULT_INK`, the one place
Nova states its house style: the sizes, widths and neutrals are the style's own
fields, and each case takes an existing role colour from it rather than a hue
this script invents. The case-to-role mapping is the study's own vocabulary and
is declared once, below.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nova.media import DEFAULT_INK, trace_axes

# A case is drawn in an existing role of the house style: a measured case in
# the confined-flux colour, its sibling in the secondary trace colour, the
# third in the plasma-cell edge colour and the known-answer control in the
# neutral contour grey, which is the style's colour for what a measurement is
# set against.
CASE_ROLES = {
    "mastu": "flux_color",
    "tcv": "thomson_secondary_color",
    "iter-stored": "flux_loop_color",
    "solovev": "contour_color",
}
LABELS = {
    "mastu": "MAST-U 45272",
    "tcv": "TCV workshop",
    "iter-stored": "ITER 135013",
    "solovev": "Solov'ev known state",
}
TOLERANCE = 1.0e-10


def _colour(case):
    return getattr(DEFAULT_INK, CASE_ROLES.get(case, "contour_color"))


def _save(figure, output):
    """Write the figure, refusing text that leaves the canvas or overlaps."""
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.canvas.draw()
    canvas = figure.bbox
    texts = [
        artist
        for artist in figure.findobj(match=plt.Text)
        if artist.get_visible() and artist.get_text().strip()
    ]
    problems = []
    boxes = []
    for artist in texts:
        box = artist.get_window_extent()
        boxes.append((artist.get_text(), box))
        corners = (
            canvas.contains(box.x0, box.y0)
            and canvas.contains(box.x1, box.y0)
            and canvas.contains(box.x0, box.y1)
            and canvas.contains(box.x1, box.y1)
        )
        if not corners:
            problems.append("outside canvas: %r" % artist.get_text())
    for first in range(len(boxes)):
        for second in range(first + 1, len(boxes)):
            one, other = boxes[first][1], boxes[second][1]
            overlap_x = min(one.x1, other.x1) - max(one.x0, other.x0)
            overlap_y = min(one.y1, other.y1) - max(one.y0, other.y0)
            if overlap_x > 1.0 and overlap_y > 1.0:
                problems.append(
                    "overlap: %r and %r" % (boxes[first][0], boxes[second][0])
                )
    if problems:
        raise SystemExit("figure refused:\n  " + "\n  ".join(problems))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="svg", metadata={"Date": None})


def _prune_ticks(axis):
    """Drop tick labels whose tick falls outside the axis view.

    A locator proposes ticks over a wider interval than the view holds, and the
    labels of the ticks it places beyond the limits keep a position outside the
    canvas. They are not drawn, but a text-geometry check reads them, so the
    view's own ticks are stated from the limits.
    """
    low, high = sorted(axis.get_xlim())
    axis.set_xticks([tick for tick in axis.get_xticks() if low <= tick <= high])
    low, high = sorted(axis.get_ylim())
    axis.set_yticks([tick for tick in axis.get_yticks() if low <= tick <= high])


def _load(root, case):
    path = root / case / (case + "-result.json")
    if not path.exists():
        return None
    return json.loads(path.read_text())


def draw(root, output, cases, title):
    style = DEFAULT_INK
    figure, (update_axis, misfit_axis) = plt.subplots(
        1, 2, figsize=(14, 7.2), dpi=style.figure_dpi
    )
    drawn = []
    ends = []
    for case in cases:
        row = _load(root, case)
        if not row or row.get("construction") == "failed":
            continue
        updates = row.get("pass_flux_update") or []
        misfits = row.get("pass_misfit") or []
        if not updates:
            continue
        colour = _colour(case)
        label = LABELS.get(case, case)
        passes = list(range(1, len(updates) + 1))
        (line,) = update_axis.semilogy(
            passes, updates, color=colour, linewidth=style.trace_linewidth, label=label
        )
        misfit_axis.plot(
            passes[: len(misfits)],
            misfits,
            color=colour,
            linewidth=style.trace_linewidth,
            label=label,
        )
        drawn.append(line)
        ends.append((colour, label))
    update_axis.axhline(
        TOLERANCE,
        color=style.contour_color,
        linestyle=":",
        linewidth=style.contour_linewidth,
    )
    update_axis.annotate(
        "tolerance 1e-10",
        xy=(0.01, TOLERANCE),
        xycoords=update_axis.get_yaxis_transform(),
        xytext=(0, 7),
        textcoords="offset points",
        color=style.contour_color,
        fontsize=style.label_fontsize,
    )
    update_axis.set_xlabel("pass")
    update_axis.set_ylabel("flux update / span")
    misfit_axis.set_xlabel("pass")
    misfit_axis.set_ylabel("row misfit")
    for axis in (update_axis, misfit_axis):
        trace_axes(axis, style)
        axis.set_xlim(left=0, right=axis.get_xlim()[1] * 1.02)
        _prune_ticks(axis)
        for tick in axis.get_xticklabels():
            tick.set_fontsize(style.label_fontsize)
        for tick in axis.get_yticklabels():
            tick.set_fontsize(style.label_fontsize)
        axis.xaxis.label.set_size(style.label_fontsize)
        axis.yaxis.label.set_size(style.label_fontsize)
    if len(drawn) > 1:
        figure.legend(
            handles=drawn,
            loc="upper center",
            ncol=len(drawn),
            frameon=False,
            fontsize=style.label_fontsize,
        )
    elif ends:
        # one series: name it at the line's own end rather than in a legend
        colour, label = ends[0]
        for axis in (update_axis, misfit_axis):
            axis.annotate(
                label,
                xy=(0.98, 0.74),
                xycoords="axes fraction",
                ha="right",
                color=colour,
                fontsize=style.label_fontsize,
            )
    _save(figure, output)
    print("WROTE %s title=%s" % (output, title))
    plt.close(figure)


def main(argv=None):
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
        "Solov'ev known state",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
