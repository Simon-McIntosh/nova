"""Write the rung probe's block and witness receipts from its cached arms.

The probe caches each arm's witness block and each certificate's witness
vector.  This reads them back and writes the two summaries the evidence
fragment cites, through the same ``block_difference`` the probe reports with,
so every number in the record is produced by committed code rather than by a
one-off command over the scratch directory.

    python scripts/iron_operator_bound/rung_receipts.py --run-dir <dir> \
        --published-block <dir>/published-block.npy \
        --published-witness <published witness.npy> \
        --output <fragment dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.iron_operator_bound.rung_probe import block_difference

ARMS = ("control", "rung128", "rung256")
CROSSED = (("rung256", "rung128"), ("control", "rung128"))
OVERLAPPED = (
    ("published", "control"),
    ("published", "rung128"),
    ("published", "rung256"),
    ("rung128", "rung256"),
)


def overlap(first, second):
    """Return the cosine, angle and relative difference of two witnesses."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    cosine = float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))
    return dict(
        cosine=cosine,
        abs_cosine=abs(cosine),
        angle_degrees=float(np.degrees(np.arccos(min(1.0, abs(cosine))))),
        relative_difference=float(
            np.linalg.norm(first - second) / np.linalg.norm(second)
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--published-block", type=Path, required=True)
    parser.add_argument("--published-witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    published = np.load(args.published_block)
    blocks = {arm: np.load(args.run_dir / f"block-{arm}-matrix.npy") for arm in ARMS}
    comparisons = [
        dict(arm=arm, **block_difference(blocks[arm], published)) for arm in ARMS
    ]
    comparisons += [
        dict(
            arm=f"{left}_vs_{right}",
            **block_difference(blocks[left], blocks[right]),
        )
        for left, right in CROSSED
    ]
    (args.output / "block-differences.json").write_text(
        json.dumps(
            dict(
                block_max=float(np.abs(published).max()),
                block_frobenius=float(np.linalg.norm(published)),
                comparisons=comparisons,
            ),
            indent=1,
        )
        + "\n"
    )

    witnesses = {
        arm: np.load(args.run_dir / f"certify-{arm}-witness.npy") for arm in ARMS
    }
    witnesses["published"] = np.load(args.published_witness)
    overlaps = [
        dict(first=left, second=right, **overlap(witnesses[left], witnesses[right]))
        for left, right in OVERLAPPED
    ]
    (args.output / "witness-overlaps.json").write_text(
        json.dumps(dict(overlaps=overlaps), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
