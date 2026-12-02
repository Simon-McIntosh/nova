"""Draw the WEST poloidal scene for the probe-geometry audit.

The left panel is the machine section: the limiter units the pulse's wall IDS
carries, the eight divertor coil sections, every ``WEST_BPOL`` probe coloured by
its residual and an arrow for the shift that would close it.  The right panel
puts the required shift against distance to the nearest divertor coil, with the
5 mm bar a mounting error has to beat.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from scripts.west_measurement_validation import inputs

DIVERTOR_NEIGHBOURHOOD_M = 0.30
PLAUSIBLE_SHIFT_MM = 5.0
SHIFT_AXIS_FLOOR_MM = 1.4
GREY = "#929292"
GREEN = "#2e8b57"
INK = "#222222"


def wall_contour():
    """Return the pulse's first-wall poloidal contour.

    The wall IDS carries the structural units as well: the inner and outer
    vessel, the divertor targets and the antenna boxes, several of them
    repeated.  The first wall is the limiter unit with the most outline points,
    which spans the whole poloidal section; drawing every unit at once overlays
    a dozen separate structures and reads as noise.

    The pulse stores two wall descriptions, so ``wall_units_from_ids`` (which
    selects exactly one) does not apply; the per-unit reader it wraps does, and
    ``wall_unit_from_ids`` is what turns a stored node into coordinates here.
    """
    import imas

    from nova.equilibrium.wall_mask import wall_unit_from_ids

    entry = imas.DBEntry(
        f"imas:hdf5?path={inputs.DATA}", "r", dd_version=inputs.DD_VERSION
    )
    try:
        wall = entry.get("wall")
        units = [
            wall_unit_from_ids(unit, index=index)
            for description in wall.description_2d
            for index, unit in enumerate(description.limiter.unit)
        ]
    finally:
        entry.close()
    if not units:
        return None
    first_wall = max(units, key=lambda unit: unit.r.size)
    return np.column_stack((first_wall.r, first_wall.z))


def coil_outlines(sections):
    """Return each divertor section as its rectangular outline."""
    outlines = []
    for radius, height, width, depth, _ in sections.values():
        outlines.append(
            np.array(
                [
                    [radius - width / 2, height - depth / 2],
                    [radius + width / 2, height - depth / 2],
                    [radius + width / 2, height + depth / 2],
                    [radius - width / 2, height + depth / 2],
                ]
            )
        )
    return outlines


def draw(record, path):
    """Draw the two-panel audit figure and save it to ``path``."""
    from nova.media.poloidal import draw_coils, draw_wall

    try:
        plt.style.use("data-ink")
    except OSError:
        pass

    rows = record["probes"]
    residual = np.array([row["residual_mT"] for row in rows])
    shift = np.array([row["shift_mm"] for row in rows])
    radius = np.array([row["radius"] for row in rows])
    height = np.array([row["height"] for row in rows])
    distance = np.array([row["distance_to_divertor_m"] for row in rows])
    near = distance <= DIVERTOR_NEIGHBOURHOOD_M

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), width_ratios=(1.35, 1.0)
    )
    contour = wall_contour()
    if contour is not None:
        draw_wall(
            left,
            radius=contour[:, 0],
            height=contour[:, 1],
            color="#333333",
            linewidth=1.2,
            zorder=1,
        )
    draw_coils(
        left,
        coil_outlines(record["coil_sections"]),
        facecolor="#dcdcdc",
        edgecolor="#333333",
        linewidth=0.8,
        zorder=3,
    )

    limit = float(np.abs(residual).max())
    scatter = left.scatter(
        radius,
        height,
        c=residual,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        s=46,
        edgecolor=INK,
        linewidth=0.5,
        zorder=5,
    )
    # Arrow length grows with the square root of the shift, capped at 0.45 m.
    scale = 0.45 / np.sqrt(1000.0)
    for row in rows:
        length = scale * np.sqrt(row["shift_mm"])
        direction = np.hypot(row["shift_r_mm"], row["shift_z_mm"]) or 1.0
        left.annotate(
            "",
            xy=(
                row["radius"] + length * row["shift_r_mm"] / direction,
                row["height"] + length * row["shift_z_mm"] / direction,
            ),
            xytext=(row["radius"], row["height"]),
            arrowprops=dict(arrowstyle="->", color="#444444", linewidth=0.8),
            zorder=4,
        )
    worst = max(rows, key=lambda item: abs(item["residual_mT"]))
    left.annotate(
        "%s\n%+.1f mT" % (worst["name"].replace("WEST_", ""), worst["residual_mT"]),
        xy=(worst["radius"], worst["height"]),
        xytext=(2.34, 0.10),
        ha="left",
        va="bottom",
        fontsize=9,
        color=INK,
        arrowprops=dict(arrowstyle="-", color="#888888", linewidth=0.6),
        zorder=6,
    )
    # A poloidal panel carries no axis: scale is read from the drawn machine.
    left.set_axis_off()
    left.set_aspect("equal")
    left.set_xlim(1.55, 3.62)
    left.set_ylim(-1.0, 1.05)
    bar = figure.colorbar(scatter, ax=left, fraction=0.03, pad=0.01)
    bar.set_label("model - measured [mT]")
    bar.outline.set_visible(False)
    left.annotate(
        "arrow: sqrt of the shift",
        xy=(1.60, -0.95),
        fontsize=9,
        color=INK,
        ha="left",
        va="bottom",
    )

    right.scatter(
        distance[~near],
        shift[~near],
        s=34,
        color=GREY,
        edgecolor="#555555",
        linewidth=0.4,
        label="more than 0.30 m from a divertor coil",
        zorder=5,
    )
    right.scatter(
        distance[near],
        shift[near],
        s=46,
        color=GREEN,
        edgecolor="#1d5e3a",
        linewidth=0.5,
        label="within 0.30 m of a divertor coil",
        zorder=6,
    )
    right.set_yscale("log")
    right.set_xlabel("distance to the nearest divertor coil [m]")
    right.set_ylabel("shift that would close the residual [mm]")
    # The floor sits below the smallest shift so every probe the 5 mm line
    # judges is drawn rather than clipped at the axis.
    right.set_ylim(SHIFT_AXIS_FLOOR_MM, 1600.0)
    right.axhline(
        PLAUSIBLE_SHIFT_MM, color="#333333", linewidth=1.2, linestyle=":", zorder=1
    )
    right.annotate(
        "5 mm: the largest mounting error\nthat would close a single probe",
        xy=(0.98, PLAUSIBLE_SHIFT_MM),
        xytext=(0.98, 5.4),
        fontsize=9,
        color=INK,
        va="bottom",
    )
    right.spines["top"].set_visible(False)
    right.spines["right"].set_visible(False)
    right.tick_params(direction="out")
    # The legend sits above the data region, so no marker is hidden under a
    # glyph and no label sits on the plotted points.
    right.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=1,
        fontsize=9,
    )

    figure.tight_layout(w_pad=3.0)
    figure.subplots_adjust(top=0.90)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
