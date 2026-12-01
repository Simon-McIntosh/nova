"""Compare two stored-case coupling captures entry by entry.

compare_captures.py <before>.npz <after>.npz
"""

from __future__ import annotations

import sys

import numpy as np


def main(argv: list[str]) -> int:
    before = np.load(argv[1])
    after = np.load(argv[2])
    missing = sorted(set(before.files) ^ set(after.files))
    if missing:
        print(f"CAPTURE_BLOCK_SET_DIFFERS {missing}")
    identical = 0
    differing = 0
    for name in sorted(set(before.files) & set(after.files)):
        one, other = before[name], after[name]
        if one.shape != other.shape:
            print(f"CAPTURE_SHAPE {name} before={one.shape} after={other.shape}")
            differing += 1
            continue
        exact = np.array_equal(one, other)
        count = int(np.count_nonzero(one != other))
        difference = float(np.max(np.abs(one - other))) if one.size else 0.0
        scale = float(np.max(np.abs(one))) if one.size else 0.0
        relative = difference / scale if scale else 0.0
        state = "identical" if exact else "differing"
        identical += exact
        differing += not exact
        print(
            f"CAPTURE {state} {name} entries={one.size} differ={count} "
            f"max_abs={difference:.3e} max_value={scale:.3e} "
            f"max_relative={relative:.3e}"
        )
    print(f"CAPTURE_SUMMARY identical_blocks={identical} differing_blocks={differing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
