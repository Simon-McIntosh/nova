"""Measure the against_first_arsinh identity row eagerly on a sample prefix."""

import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))

from nova.jax.config import configure_dtypes

configure_dtypes()

import test_vertex_term_tangents as vt  # noqa: E402

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
NAMES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["against_first_arsinh"]


def prefix(tree):
    return jax.tree.map(lambda leaf: np.asarray(leaf)[:LIMIT], tree)


def same_bits(left, right):
    leaves_left, leaves_right = jax.tree.leaves(left), jax.tree.leaves(right)
    return all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(leaves_left, leaves_right, strict=True)
    )


vt.SAMPLES = LIMIT
for name in NAMES:
  tangent, primal, primals, tangents = vt.CASES[name]
  p, t = prefix(primals), prefix(tangents)
  got = tangent(p, t)
  expected = jax.jvp(primal, p, t)
  errors = vt._normwise(got[1], expected[1])
  print(
    f"{name} samples={LIMIT} worst={float(errors.max()):.3e} "
    f"covered_1e-9={float(np.mean(errors <= 1e-9)):.4f} "
    f"failing={int(np.sum(errors > 1e-9))} "
    f"primal_bits_jvp={same_bits(got[0], expected[0])}",
    flush=True,
  )
  failing = np.flatnonzero(errors > 1e-9)
  print("first failing samples", failing[:20].tolist(), flush=True)
  print(
    "blocks",
    {
        "uniform": int(np.sum(failing < 5000)),
        "vertical": int(np.sum((failing >= 5000) & (failing < 6000))),
        "near-end-0": int(np.sum((failing >= 6000) & (failing < 7000))),
        "near-end-1": int(np.sum((failing >= 7000) & (failing < 8000))),
        "near-mid": int(np.sum((failing >= 8000) & (failing < 9000))),
        "rest": int(np.sum(failing >= 9000)),
    },
    flush=True,
)