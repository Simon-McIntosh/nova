"""Render one solved MAST state as a line-contour poloidal panel.

The panel draws the solved flux as unfilled contours at levels spanning the
plasma range with the separatrix level included, over the vessel, and marks
Nova's axis and selected saddle beside EFIT's own axis and X points in a
second style, so the agreement the gate scores is visible rather than tabulated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from nova.media.ink import DEFAULT_INK, InkStyle, poloidal_axes
from nova.media.poloidal import (
    contour_levels,
    draw_boundary,
    draw_flux_contours,
    draw_nulls,
    draw_wall,
)

NOVA_COLOUR = "#d1495b"
REFERENCE_COLOUR = "#087e8b"

STYLE = InkStyle(
    flux_color=NOVA_COLOUR,
    separatrix_color=NOVA_COLOUR,
    contour_color=NOVA_COLOUR,
    axis_color=NOVA_COLOUR,
    xpoint_color=NOVA_COLOUR,
)


def _finite_points(values, *, minimum: int = 1) -> np.ndarray:
    """Return the finite rows of a stored point list as an (n, 2) array."""

    points = np.asarray(values, dtype=float)
    if points.ndim == 1 and points.size == 2:
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != 2:
        return np.empty((0, 2))
    points = points[np.isfinite(points).all(axis=1)]
    return points if len(points) >= minimum else np.empty((0, 2))


def _text_issues(figure) -> list[str]:
    """Return every text artist that leaves the canvas or overlaps another."""

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    boxes = [
        (text.get_text(), text.get_window_extent(renderer))
        for text in figure.findobj(matplotlib.text.Text)
        if text.get_visible() and text.get_text().strip()
    ]
    issues = []
    for text, box in boxes:
        if (
            box.x0 < canvas.x0
            or box.y0 < canvas.y0
            or box.x1 > canvas.x1
            or box.y1 > canvas.y1
        ):
            issues.append(f"text {text!r} leaves the canvas")
    for index, (first_text, first) in enumerate(boxes):
        for second_text, second in boxes[index + 1 :]:
            if first.overlaps(second):
                issues.append(f"text {first_text!r} overlaps text {second_text!r}")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arm", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, default=14)
    arguments = parser.parse_args()

    prefix = f"arm_{arguments.arm:02d}_"
    with np.load(arguments.cache, allow_pickle=False) as stored:
        metadata = json.loads(str(stored["metadata"].item()))
        row = metadata["rows"][arguments.arm]
        radius = np.asarray(stored[f"{prefix}radius"], dtype=float)
        height = np.asarray(stored[f"{prefix}height"], dtype=float)
        flux = np.asarray(stored[f"{prefix}flux"], dtype=float)
        axis = _finite_points(stored[f"{prefix}axis"])
        saddle = _finite_points(stored[f"{prefix}selected_saddle"])
        wall = _finite_points(stored[f"{prefix}wall"], minimum=3)
        efit_lcfs = _finite_points(stored[f"{prefix}efit_lcfs"], minimum=3)
        efit_x = _finite_points(stored[f"{prefix}efit_x_points"])
        efit_axis = _finite_points(stored[f"{prefix}efit_axis"])
        boundary_flux = float(np.asarray(stored[f"{prefix}binding_flux"]))
        axis_flux = float(np.asarray(stored[f"{prefix}nova_axis_flux_wb"]))

    levels = contour_levels(
        flux, arguments.levels, boundary=boundary_flux, axis=axis_flux
    )
    figure, axes = plt.subplots(figsize=(7.2, 7.2), constrained_layout=True)
    poloidal_axes(axes)
    draw_flux_contours(
        axes,
        radius,
        height,
        flux,
        levels,
        style=STYLE,
        wall=wall if len(wall) else None,
        color=NOVA_COLOUR,
        linewidth=0.6,
    )
    if len(efit_lcfs):
        draw_boundary(
            axes,
            efit_lcfs[:, 0],
            efit_lcfs[:, 1],
            color=REFERENCE_COLOUR,
            linewidth=1.2,
        )
    if len(wall):
        draw_wall(axes, units=wall, color="#111111", linewidth=1.0)
    draw_nulls(
        axes,
        magnetic_axis=axis[0] if len(axis) else None,
        x_points=saddle,
        style=STYLE,
        contain=wall if len(wall) else None,
    )
    if len(efit_x):
        axes.plot(
            efit_x[:, 0],
            efit_x[:, 1],
            linestyle="none",
            marker="x",
            markersize=7,
            markeredgewidth=1.1,
            color=REFERENCE_COLOUR,
            zorder=DEFAULT_INK.zorder_markers + 1,
        )
    if len(efit_axis):
        axes.plot(
            efit_axis[0, 0],
            efit_axis[0, 1],
            linestyle="none",
            marker="^",
            markersize=7,
            markerfacecolor="none",
            markeredgecolor=REFERENCE_COLOUR,
            markeredgewidth=1.1,
            zorder=DEFAULT_INK.zorder_markers + 1,
        )
    handles = [
        Line2D([0], [0], color=NOVA_COLOUR, lw=1.4, label="Nova solved flux"),
        Line2D([0], [0], color=REFERENCE_COLOUR, lw=1.2, label="EFIT LCFS"),
        Line2D([0], [0], marker="^", color=NOVA_COLOUR, lw=0, label="Nova axis"),
        Line2D([0], [0], marker="X", color=NOVA_COLOUR, lw=0, label="Nova saddle"),
        Line2D(
            [0], [0], marker="x", color=REFERENCE_COLOUR, lw=0, label="EFIT X point"
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            markerfacecolor="none",
            markeredgecolor=REFERENCE_COLOUR,
            lw=0,
            label="EFIT axis",
        ),
        Line2D([0], [0], color="#111111", lw=1.0, label="vessel"),
    ]
    figure.legend(
        handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=8
    )

    issues = _text_issues(figure)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.output, bbox_inches="tight")
    print(
        json.dumps(
            {
                "output": str(arguments.output),
                "arm": arguments.arm,
                "identity": row["identity"],
                "reading": row["arm"],
                "converged": row["converged"],
                "terminal_residual": row["terminal_residual"],
                "level_min": float(levels[0]),
                "level_max": float(levels[-1]),
                "separatrix_level": boundary_flux,
                "text_issues": issues,
            },
            indent=2,
        )
    )
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
