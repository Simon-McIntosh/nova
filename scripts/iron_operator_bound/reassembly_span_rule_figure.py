"""Plot the graded 16/80 quotient for the three near-pair rules.

Each assembly's largest metric-weighted quotient is read as its excess over the
bound on a symmetric-log axis, so the original operator at two and a half parts
in a hundred, the elongation ladder at three parts in a hundred thousand and the
span-scaled assembly at whatever it reads are all visible against one zero. The
panel itself is the one the before-and-after figure draws, taken as a list of
series so the same axis, tick selection and label placement serve both figures.
The planted control on the span-scaled operator is an open mark, because it
tests the instrument rather than the operator.

The span-scaled reading is taken from the certificate when one is present: the
Cholesky factorization decides the bound and inverse iteration through the
factor returns the quotient to near machine precision. Its eigen-residual is
smaller than the marker that draws it, so the figure plots values alone and the
residuals are tabulated in the evidence.

    python scripts/iron_operator_bound/reassembly_span_rule_figure.py \
        --old <dir> --ladder <dir> --new <dir> \
        --figure docs/figures/.../three-rules.svg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.iron_operator_bound.figure import check_labels, style  # noqa: E402
from scripts.iron_operator_bound.reassembly_figure import (  # noqa: E402
    CONTROL,
    PRIOR,
    SUBJECT,
    Series,
    bound_panel,
    receipt,
)

LADDER = "#5b7fa6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--ladder", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    style()
    series = []
    original = receipt(args.old, "bound-graded-16-80.json")
    ladder = receipt(args.ladder, "bound-graded-16-80.json")
    # The certificate settles the span-scaled quotient where the monitored
    # solve's residual cannot, so it is the reading drawn when it exists.
    span = receipt(args.new, "certify-graded-16-80.json")
    if span is None:
        span = receipt(args.new, "bound-graded-16-80.json")
    control = receipt(args.new, "control-graded-16-80.json")
    if original is not None:
        series.append(
            Series(
                "original",
                float(original["maximum"]),
                PRIOR,
            )
        )
    if ladder is not None:
        series.append(
            Series(
                "elongation ladder",
                float(ladder["maximum"]),
                LADDER,
            )
        )
    if span is not None:
        series.append(
            Series(
                "span-scaled",
                float(span["maximum"]),
                SUBJECT,
            )
        )
    if control is not None:
        series.append(
            Series(
                "planted control",
                float(control["maximum"]),
                CONTROL,
            )
        )
    figure, axis = plt.subplots(figsize=(14, 7.2))
    bound_panel(axis, series)
    figure.tight_layout()
    check_labels(figure)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure.with_suffix(".svg"))
    print(args.figure.with_suffix(".svg"))


if __name__ == "__main__":
    main()
