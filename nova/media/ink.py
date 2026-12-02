"""The imas-ink house style for Nova figures, in one place.

Every visual constant Nova's figures use lives on :class:`InkStyle`, so a
figure cannot carry a weight or a grey that disagrees with its neighbour: a
value that exists once cannot drift from itself. Upstream imas-ink remains the
authority for what the values ARE; this module is the single place Nova states
them, and the pinning test asserts the two still agree.

Field spellings follow the call sites that already read them, which differ from
upstream imas-ink in three places. The correspondence is fixed and worth
recording, because the upstream names describe what a contour *is* while these
describe where it is drawn:

===========================  ==============================
This module                   imas-ink ``InkStyle``
===========================  ==============================
``contour_color``             ``sol_color``
``contour_linewidth``         ``sol_linewidth``
``separatrix_color``          ``sep_color``
``separatrix_linewidth``      ``sep_linewidth``
===========================  ==============================

The plasma-cell fields share the purple of the interactive poloidal view.
That view's palette is
deliberately *not* imas-ink -- its wall, coil and contour greys are darker so
they read on a screen rather than on paper -- so only the purple is shared
here, and the rest of that palette stays where it is. Sharing the whole thing
would silently restyle a served application.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib


@dataclass(frozen=True)
class InkStyle:
    """Visual constants for a poloidal scene and its one-dimensional traces."""

    # Confined flux surfaces -- closed contours enclosing the magnetic axis.
    flux_color: str = "#3366cc"
    flux_linewidth: float = 0.7

    # Open and scrape-off contours. Subordinate to the confined region, so
    # they are visible without competing with it.
    contour_color: str = "#999999"
    contour_linewidth: float = 0.35

    # The boundary flux surface.
    separatrix_color: str = "#cc0000"
    separatrix_linewidth: float = 1.5

    # First wall.
    wall_color: str = "#000000"
    wall_linewidth: float = 1.0

    # Active-coil sections: an outline and no fill, so a coil never hides a
    # contour crossing it.
    coil_edgecolor: str = "#888888"
    coil_facecolor: str = "none"
    coil_linewidth: float = 0.4

    # Plasma cells. A wall- or separatrix-clipped cell is drawn as its clipped
    # polygon, never as the unclipped hexagon.
    plasma_facecolor: str = "#d7c3f0"
    plasma_alpha: float = 0.85
    plasma_edgecolor: str = "#a98fd0"
    plasma_edge_alpha: float = 0.45
    plasma_linewidth: float = 0.5

    # Topology markers. The three shapes stay distinguishable in greyscale.
    # The null vocabulary is a solid triangle for the axis, a filled cross for
    # the admitted saddle and hollow for every other qualified null. Both
    # markers must therefore HAVE a face: "." and "x" are line markers with no
    # face, so `markerfacecolor="none"` is silently inert on them and a hollow
    # null renders identically to a filled one. That is what made a reference
    # x-point indistinguishable from the saddle the solve actually chose.
    axis_marker: str = "^"
    axis_markersize: float = 6.5
    axis_color: str = "#cc0000"
    xpoint_marker: str = "X"
    xpoint_markersize: float = 7.5
    xpoint_markeredgewidth: float = 1.2
    xpoint_color: str = "#cc0000"
    strike_marker: str = "o"
    strike_markersize: float = 4.0
    strike_markeredgewidth: float = 0.8
    strike_color: str = "#cc0000"
    strike_markeredgecolor: str = "white"

    # Magnetic diagnostics.
    probe_color: str = "#888888"
    probe_markersize: float = 2.5
    flux_loop_color: str = "#666666"
    flux_loop_markersize: float = 3.0

    # Thomson scattering. Two colours so co-located strings of different
    # orientation or system stay separable; the second is imas-ink's own
    # secondary-orientation colour rather than a fresh invention.
    thomson_primary_color: str = "#3366cc"
    thomson_secondary_color: str = "#cc7722"
    thomson_markersize: float = 2.0
    thomson_chord_linewidth: float = 0.5
    thomson_chord_alpha: float = 0.55

    # One-dimensional traces.
    trace_linewidth: float = 1.2
    trace_markersize: float = 3.0
    trace_cursor_color: str = "#cc0000"
    trace_cursor_linewidth: float = 1.0

    # Text.
    label_fontsize: float = 8.0
    label_bbox: dict = field(
        default_factory=lambda: {
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "none",
            "pad": 2,
        }
    )

    # Figure.
    figure_facecolor: str = "white"
    figure_dpi: int = 120

    # Draw order. Contours sit under the machine so a wall or coil edge stays
    # readable where flux crowds it; markers and labels sit above everything.
    zorder_flux: int = 2
    zorder_plasma: int = 2
    zorder_coils: int = 3
    zorder_wall: int = 4
    zorder_separatrix: int = 5
    zorder_thomson: int = 6
    zorder_markers: int = 6
    zorder_label: int = 7

    def variant(self, **overrides) -> InkStyle:
        """Return this style with ``overrides`` applied.

        A figure that needs one different weight takes a variant rather than
        mutating the shared default, which is frozen for exactly that reason.
        """
        return replace(self, **overrides)


DEFAULT_INK = InkStyle()
"""The style every Nova figure uses unless it is handed another."""


def poloidal_axes(
    axes: matplotlib.axes.Axes, style: InkStyle = DEFAULT_INK
) -> matplotlib.axes.Axes:
    """Prepare ``axes`` for a poloidal scene: equal aspect, no chrome at all.

    A poloidal plot carries its own scale through the machine drawn in it, so
    spines and ticks add furniture without adding information, and a distorted
    aspect would misreport the shape that is the whole subject of the figure.
    """
    axes.set_aspect("equal")
    axes.set_axis_off()
    axes.grid(False)
    axes.set_facecolor(style.figure_facecolor)
    return axes


def trace_axes(
    axes: matplotlib.axes.Axes, style: InkStyle = DEFAULT_INK
) -> matplotlib.axes.Axes:
    """Prepare ``axes`` for a one-dimensional trace: despined, never gridded.

    Only the left and bottom spines survive. Gridlines are removed rather than
    left to the active rcParams, so a figure looks the same whatever style
    sheet a caller loaded before importing this module.
    """
    axes.grid(False)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    axes.tick_params(
        axis="both", which="both", labelsize=style.label_fontsize, direction="out"
    )
    for side in ("left", "bottom"):
        axes.spines[side].set_linewidth(0.8)
    axes.set_facecolor(style.figure_facecolor)
    return axes


def save_figure(figure, path, *, direct_labels=(), series=()):
    """Save an SVG after refusing clipped or overlapping text and data labels.

    Figures use the slide width of 31.1 cm; extra canvas height scales with
    that width. The caller owns the layout and must move any refused label.
    """
    from pathlib import Path
    import xml.etree.ElementTree as ET

    from matplotlib.text import Text

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.get_window_extent(renderer)
    boxes = []
    for artist in figure.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        axes = artist.axes
        if axes is not None:
            if not axes.axison and artist not in axes.texts:
                continue
            outside_view = False
            for axis, limits in (
                (axes.xaxis, axes.get_xlim()),
                (axes.yaxis, axes.get_ylim()),
            ):
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    if artist in (tick.label1, tick.label2):
                        outside_view |= not min(limits) <= tick.get_loc() <= max(limits)
            if outside_view:
                continue
        box = artist.get_window_extent(renderer)
        if not canvas.contains(box.x0, box.y0) or not canvas.contains(box.x1, box.y1):
            raise ValueError(f"figure text outside canvas: {artist.get_text()!r}")
        boxes.append((artist.get_text(), box))
    for index, (name, box) in enumerate(boxes):
        for other_name, other in boxes[index + 1 :]:
            if box.overlaps(other):
                raise ValueError(f"figure text overlaps: {name!r}, {other_name!r}")
    for label in direct_labels:
        box = label.get_window_extent(renderer)
        for line in series:
            points = line.axes.transData.transform(line.get_path().vertices)
            if any(box.contains(x, y) for x, y in points):
                raise ValueError(f"figure label covers data: {label.get_text()!r}")
    path = Path(path)
    if path.suffix != ".svg":
        raise ValueError("save_figure requires one SVG artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="svg")
    tree = ET.parse(path)
    root = tree.getroot()
    root.set("width", "31.1cm")
    root.set("height", f"{31.1 * figure.get_figheight() / figure.get_figwidth():.4f}cm")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    print(
        f"FIGURE-CHECK {path.name}: {len(boxes)} text boxes; no clipping or overlap",
        flush=True,
    )
    return {"text_boxes": len(boxes), "canvas_inches": list(figure.get_size_inches())}
