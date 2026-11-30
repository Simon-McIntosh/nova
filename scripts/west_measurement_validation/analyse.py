"""Re-score a completed measurement receipt from its saved model values.

The receipt carries the air arm, the iron arms' iron-only contributions and the
measured vectors, so the comparison table is rebuilt through the same
``assemble``/``score`` functions the measurement used.  Nothing is re-solved and
no model value is recomputed, so a re-score cannot drift from the run.

Usage:
``python -m scripts.west_measurement_validation.analyse --receipt <path>``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.west_measurement_validation.measure import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    record = json.loads(args.receipt.read_text())
    if record.get("phase") not in ("complete", "scored"):
        raise SystemExit(f"the receipt is in phase {record.get('phase')!r}")
    score(record, args.permutations)
    record["phase"] = "scored"
    target = args.output or args.receipt.with_name("scored.json")
    target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("WROTE " + str(target), flush=True)


if __name__ == "__main__":
    main()
