"""Compare ``_across_the_range_differential`` with the linearised primal."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from nova.jax.config import configure_dtypes

configure_dtypes()
assert jax.config.jax_enable_x64 is True

import nova.biot.momentchannel as mc  # noqa: E402
import nova.biot.rangefunction as rf  # noqa: E402

term = ([jnp.asarray(2.5), jnp.asarray(-1.5)], jnp.asarray(0.75), jnp.asarray(4.5))
d_term = ([jnp.asarray(0.25), jnp.asarray(-0.1)], jnp.asarray(0.125), jnp.asarray(0.5))

hand = mc._across_the_range_differential(d_term)
wrapper = rf._across_the_range_tangent(term, d_term)[1]
direct = jax.jvp(rf.across_the_range, (term,), (d_term,))[1]
for name, series in (("differential", hand), ("wrapper", wrapper), ("jvp", direct)):
    print(name, [float(np.asarray(value)) for value in series], flush=True)
print(
    "ratio",
    [
        float(np.asarray(left) / np.asarray(right))
        for left, right in zip(hand, direct, strict=True)
    ],
    flush=True,
)