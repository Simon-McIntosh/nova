"""Test the air-core residual's coil scaling under the data-dictionary projection.

``residual_history.py`` attributes the landed single-sample residual over the
whole archived pulse: a pre-pulse window fixes each probe's offset and drift,
then the structure (coil currents) and eddy (their time derivative) terms are
fitted over the ramp.  The archived pulse is not readable from every account,
so this script repeats the coil-scaling half on a current-ramp slice that is
carried with the curated data, and asks only the question a ramp can answer:
does the measured residual still follow the coil currents once the probe field
is projected the way the data dictionary defines it?

What a ramp cannot answer is named rather than approximated.  The slice begins
at 32.5987 s with the coils already energised, so there is no pre-pulse window
and no anchored offset and drift; the offset-and-drift block is reported as
part of the free design, with the degeneracy the archive run already measured,
and nothing is claimed from it.

Both projection conventions are carried through the identical construction, so
the difference between them is the convention alone.  The old convention is
``project(field, -angles)``: ``cos`` is even and ``sin`` odd, so negating the
angle is exactly the former plus sign on the vertical term.

::

    python -m scripts.west_measurement_validation.residual_scaling \
        --history <dd4 pulse dir> --output <residual-scaling.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

assert jax.config.jax_enable_x64

from scripts.west_measurement_validation import inputs, residual_history  # noqa: E402

WINDOW = 47
POLYORDER = 2


def share(row, key, term):
    return row[key]["shares"][term]


def summarise(rows, key, term):
    values = np.array([share(row, key, term) for row in rows])
    return dict(
        mean=float(values.mean()),
        median=float(np.median(values)),
        minimum=float(values.min()),
        maximum=float(values.max()),
        majority=int(np.sum(values > 0.5)),
    )


def published(sequence):
    """Return a sequence's shares and fit quality without its coefficient vector."""
    condition = float(sequence["condition"])
    return dict(
        order=sequence["order"],
        shares=sequence["shares"],
        rms_mT=sequence["rms_mT"],
        condition=condition if np.isfinite(condition) else None,
    )


def convention(record, sign):
    """Score the free and reverse designs with one projection convention."""
    angles = record["angles"] * sign
    response = residual_history.unit_response(record["points"], angles)
    group_response = np.array(
        [response[group["members"]].sum(axis=0) for group in record["groups"]]
    )
    air = group_response.T @ record["currents"]
    mask = record["coverage"]
    tau = record["times"][mask] - record["pf_start"]
    currents = record["currents"][:, mask]
    derivatives = record["derivatives"][:, mask]
    residual = 1e3 * (record["measured"][:, mask] - air[:, mask])
    rows = []
    for index in range(residual.shape[0]):
        target = residual[index]
        rows.append(
            dict(
                probe=record["probe_names"][index],
                residual_rms_mT=float(np.sqrt(np.mean(target**2))),
                free=published(
                    residual_history.sequence(
                        tau,
                        currents,
                        derivatives,
                        target,
                        ("offset, drift", "structure", "eddy"),
                    )
                ),
                reverse=published(
                    residual_history.sequence(
                        tau,
                        currents,
                        derivatives,
                        target,
                        ("structure", "eddy", "offset, drift"),
                    )
                ),
            )
        )
    sample_rms = np.sqrt(np.mean(residual**2, axis=0))
    return dict(
        samples=int(mask.sum()),
        residual_rms_mT=dict(
            mean=float(sample_rms.mean()),
            minimum=float(sample_rms.min()),
            maximum=float(sample_rms.max()),
        ),
        free_structure=summarise(rows, "free", "structure"),
        free_eddy=summarise(rows, "free", "eddy"),
        reverse_structure=summarise(rows, "reverse", "structure"),
        reverse_eddy=summarise(rows, "reverse", "eddy"),
        probes=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--dd-version", default="4.1.0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs.ARCHIVE = args.history.resolve()
    inputs.ARCHIVE_DD_VERSION = args.dd_version
    residual_history.SAVGOL_WINDOW = WINDOW
    residual_history.SAVGOL_POLYORDER = POLYORDER
    record = residual_history.history()
    duration = float(record["times"][-1] - record["times"][0])
    result = dict(
        history=str(args.history.resolve()),
        dd_version=args.dd_version,
        formatter=dict(
            window=WINDOW, polyorder=POLYORDER, samples=len(record["times"])
        ),
        interval=[float(record["times"][0]), float(record["times"][-1])],
        duration_s=duration,
        plasma_current_A=[
            float(record["plasma_current"][0]),
            float(record["plasma_current"][-1]),
        ],
        coil_current_span_A={
            group["label"]: float(np.ptp(record["currents"][index]))
            for index, group in enumerate(record["groups"])
        },
        anchored=dict(
            available=False,
            reason=(
                "the slice begins with the coils already energised; "
                "no pre-pulse window is carried"
            ),
        ),
        dictionary=convention(record, +1),
        non_dictionary=convention(record, -1),
    )
    result["difference"] = dict(
        residual_rms_mT=float(
            result["dictionary"]["residual_rms_mT"]["mean"]
            - result["non_dictionary"]["residual_rms_mT"]["mean"]
        ),
        reverse_structure_median=float(
            result["dictionary"]["reverse_structure"]["median"]
            - result["non_dictionary"]["reverse_structure"]["median"]
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "DICTIONARY "
        + json.dumps(
            dict(
                rms=result["dictionary"]["residual_rms_mT"],
                reverse_structure=result["dictionary"]["reverse_structure"],
                random=result["dictionary"]["free_structure"],
            )
        ),
        flush=True,
    )
    print(
        "NON_DICTIONARY "
        + json.dumps(
            dict(
                rms=result["non_dictionary"]["residual_rms_mT"],
                reverse_structure=result["non_dictionary"]["reverse_structure"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
