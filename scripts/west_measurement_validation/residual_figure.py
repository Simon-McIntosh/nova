"""Draw the WEST 57410 air-core residual against the coil ramp rate.

The panel exists to show WHEN the air-core model departs from the probes, not
only by how much at the landed sample: the residual RMS across the 55 poloidal
probes is drawn over the whole archived pulse, with the pre-pulse window, the
first coil-current sample and the quiet sample the receipt scores marked.

The series are rebuilt here from the same inputs the measurement reads, so the
figure and the receipt cannot drift apart.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

assert jax.config.jax_enable_x64

from nova.media.ink import trace_axes  # noqa: E402
from scripts.west_measurement_validation import residual_history  # noqa: E402

STYLE = Path.home() / ".config" / "matplotlib" / "stylelib" / "data-ink.mplstyle"

FEATURE = "#2e8b57"
NEUTRAL = "#929292"
LIMIT = "#6e6e6e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raster", type=Path)
    args = parser.parse_args()

    record = residual_history.history()
    quiet = residual_history.quiet(record)
    mask = record["coverage"]
    times = record["times"][mask]
    residual = 1e3 * (record["measured"][:, mask] - record["air"][:, mask])
    rms = np.array(np.sqrt(np.mean(residual**2, axis=0)))
    speed = 1e-3 * np.abs(record["derivatives"][:, mask]).max(axis=0)

    plt.style.use(str(STYLE))
    figure, (upper, lower) = plt.subplots(
        2,
        1,
        figsize=(14.0, 7.2),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    upper.plot(times, rms, color=FEATURE, linewidth=2.6, zorder=4)
    lower.plot(times, speed, color=NEUTRAL, linewidth=2.0, zorder=2)

    upper.axvline(record["pf_start"], color=LIMIT, linestyle=(0, (2, 4)), linewidth=1.2)
    upper.text(
        0.03,
        0.90,
        "pre-pulse window",
        transform=upper.transAxes,
        fontsize=14,
        color=LIMIT,
    )
    pick = quiet["pick"]
    for axis in (upper, lower):
        axis.axvline(pick["time"], color=LIMIT, linestyle=(0, (1, 3)), linewidth=1.0)
        trace_axes(axis)

    upper.set_ylabel("air-core residual RMS [mT]")
    lower.set_ylabel("max coil |dI/dt| [kA/s]")
    lower.set_xlabel("time [s]")
    upper.set_ylim(bottom=0.0)
    lower.set_ylim(bottom=0.0)

    handles = [
        Line2D([], [], color=FEATURE, linewidth=2.6, label="air-core residual"),
        Line2D([], [], color=NEUTRAL, linewidth=2.0, label="coil ramp rate"),
        Line2D(
            [],
            [],
            color=LIMIT,
            linewidth=1.2,
            linestyle=(0, (2, 4)),
            label="first coil-current sample",
        ),
        Line2D(
            [],
            [],
            color=LIMIT,
            linewidth=1.0,
            linestyle=(0, (1, 3)),
            label="quiet sample scored",
        ),
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="svg", metadata={"Date": None})
    print(f"wrote {args.output}")
    print(f"QUIET {quiet}")
    if args.raster is not None:
        figure.savefig(args.raster, format="png", dpi=200)
        print(f"wrote {args.raster}")


if __name__ == "__main__":
    main()
