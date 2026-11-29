"""Displace one stored saddle past the gate limit and report what the scorer does.

The demonstration saddle gate must fail on a bank whose stored saddle sits
further than 0.04 m from its EFIT X point.  The mutation is
written to a named path so the failure is reproduced by the scorer rather than
asserted here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--offset-m", type=float, default=0.05)
    arguments = parser.parse_args()

    payload = json.loads(arguments.bank.read_text())
    row = payload["rows"][arguments.row]
    saddle = np.asarray(row["nova_selected_saddle_m"], dtype=float)
    shifted = saddle + np.array([0.0, arguments.offset_m])
    row["nova_selected_saddle_m"] = shifted.tolist()
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "mutated_row": row["identity"],
                "arm": row["arm"],
                "saddle_m_before": saddle.tolist(),
                "saddle_m_after": shifted.tolist(),
                "offset_m": arguments.offset_m,
                "output": str(arguments.output),
            }
        )
    )


if __name__ == "__main__":
    main()
