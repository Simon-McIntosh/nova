"""Replay the August stall series through this node's tail-contraction extractor.

The August driver cannot be re-run at its own revision: it predates the typed
solve request seam this node's driver is built on, and ``nova/equilibrium/
solve_request.py`` does not exist at ``a6f3db2b``.  So the arm's August
behaviour is replayed from the values the August report prints, through the
same ``_tail_contraction`` the head measurement uses.  The check passes only if
that extractor recovers the report's stated contraction and budget, which is
what makes a head q computed the same way comparable with the August q.

Run from the repository root with the shared environment interpreter.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contraction import tail_contraction  # noqa: E402


PRODUCTION_CRITERION = 1.0e-8


# Post-routing promotion-scale residual, MAST 21978/35 pure, from
# crew/reports/s16-landing-20260826/residual-stall-characterization.md.
# The first value and the terminal are exact as printed; the eleven
# intermediate values carry the eight significant digits that report shows.
AUGUST_SERIES = [
    0.006699021397243278,
    0.00646193,
    0.01170399,
    0.00604806,
    0.00586312,
    0.00568501,
    0.00551142,
    0.00534189,
    0.00517842,
    0.00501998,
    0.00486539,
    0.00471825,
    0.0045902694042077455,
]

REPORTED_Q = 0.96987
REPORTED_PROMOTIONS_TO_CRITERION = 425


def main() -> int:
    q = tail_contraction(AUGUST_SERIES, 9)
    terminal = AUGUST_SERIES[-1]
    promotions = math.log(PRODUCTION_CRITERION / terminal) / math.log(q)
    print(f"q_tail_nine={q!r}")
    print(f"terminal={terminal!r}")
    print(f"promotions_to_criterion={promotions:.1f}")
    q_ok = abs(q - REPORTED_Q) <= 5.0e-4
    budget_ok = abs(promotions - REPORTED_PROMOTIONS_TO_CRITERION) <= 10.0
    print(f"q_matches_report={q_ok}")
    print(f"budget_matches_report={budget_ok}")
    return 0 if (q_ok and budget_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
