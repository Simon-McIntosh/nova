"""Compare ``_pole_contraction_tangent`` per input with jvp of the primal."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))

from nova.jax.config import configure_dtypes

configure_dtypes()
assert jax.config.jax_enable_x64 is True

import nova.biot.momentchannel as mc  # noqa: E402
import nova.biot.polygonanalytic as pa  # noqa: E402
import test_edge_term_tangents as et  # noqa: E402

NODES = et.NODES
extended, d_extended = et.CASES["edge_integrands"][-2:]


def as_tree(tree):
    out = []
    for value in tree:
        if isinstance(value, tuple):
            out.append(tuple(jnp.asarray(item) for item in value))
        else:
            out.append(jnp.asarray(value))
    return tuple(out)


p = as_tree(extended)
t = as_tree(d_extended)
edge, d_edge = pa._edge_tangent(*p[:3], *t[:3], NODES, xp=jnp)
vertex, d_vertex = pa._vertex_tangent(
    *p[:2], *p[2][:2], *t[:2], *t[2][:2], NODES, residual=True, xp=jnp
)
c = pa._EdgeReductionTangent(edge, d_edge, vertex, d_vertex)
factors, d_factors = c.plane[0][0], c.plane[1][0]
poles, d_poles = c.plane[0][1], c.plane[1][1]


def hand_weight():
    coefficients = [0.0, 0.0, 1.0]
    primitive = [pa._EdgeScalar(0.0)] + [
        pa._EdgeScalar.lift(value) / (order + 1.0)
        for order, value in enumerate(coefficients)
    ]
    weight = pa._edge_range([], 0.0, 0.0)
    for coefficient in reversed(primitive):
        weight = pa._edge_total(
            pa._edge_product(weight, (pa._VARIABLE, ([], None, None))),
            pa._edge_range([], coefficient, coefficient),
        )
    return weight


term = pa._edge_product(hand_weight(), c.over_plane)
NUMERATOR = term[0], term[1]
SHIFT = factors[3], d_factors[3]
SEED = poles[0], d_poles[0]
FAMILY = poles[2], d_poles[2]
MOMENTS = vertex.moments, d_vertex["moments"]
INPUTS = (NUMERATOR, SHIFT, SEED, FAMILY, MOMENTS)


def primal(numerator, shift, seed, family, moments):
    return mc._pole_contraction(
        numerator, shift, seed, family, moments, False, xp=jnp
    )


def hand(numerator, d_numerator, shift, d_shift, seed, d_seed, family, d_family,
         moments, d_moments):
    return mc._pole_contraction_tangent(
        numerator, d_numerator, shift, d_shift, seed, d_seed, family, d_family,
        moments, d_moments, False, xp=jnp,
    )


def relative(got, expected):
    worst = 0.0
    over = 0
    for left, right in zip(
        jax.tree.leaves(got), jax.tree.leaves(expected), strict=True
    ):
        left = np.asarray(left)
        right = np.asarray(right)
        scale = np.maximum(np.abs(right), 1e-300)
        rel = np.abs(left - right) / scale
        worst = max(worst, float(np.nanmax(rel)))
        over += int(np.sum(rel > 1e-9))
    return worst, over


hands = hand(*(leaf for pair in INPUTS for leaf in pair))
truth = jax.jvp(
    primal,
    tuple(value for value, _ in INPUTS),
    tuple(tangent for _, tangent in INPUTS),
)[1]
worst, over = relative(hands[1], truth)
print(f"all inputs: worst={worst:.3e} over={over}", flush=True)
print("value_gap", float(np.max(np.abs(np.asarray(hands[0]) - np.asarray(truth * 0 + primal(*[v for v, _ in INPUTS]))))), flush=True)

def zeros(leaf):
    return jax.tree.map(jnp.zeros_like, leaf)


def zeros_pair(leaf):
    return zeros(leaf)


for keep in (0,1,2,3,4,"pairs"):
    selected = range(5) if keep == "pairs" else (keep,)
    pairs = []
    for index, (value, tangent) in enumerate(INPUTS):
        pairs.append((value, tangent if index in selected else zeros(tangent)))
    masked_hand = hand(*(leaf for pair in pairs for leaf in pair))[1]
    masked_truth = jax.jvp(
        primal,
        tuple(value for value, _ in pairs),
        tuple(tangent for _, tangent in pairs),
    )[1]
    worst, over = relative(masked_hand, masked_truth)
    print(f"only input {keep}: worst={worst:.3e} over={over}", flush=True)


singles = 0.0
for index in range(5):
    pairs = []
    for other, (value, tangent) in enumerate(INPUTS):
        pairs.append((value, tangent if other == index else zeros_pair(tangent)))
    singles = singles + jax.jvp(
        primal,
        tuple(value for value, _ in pairs),
        tuple(tangent for _, tangent in pairs),
    )[1]
print(
    "truth linearity gap:",
    float(np.max(np.abs(np.asarray(singles) - np.asarray(truth)))),
    flush=True,
)


def scaled(pairs, coefficient):
    out = []
    for value, tangent in pairs:
        out.append(
            jax.tree.map(lambda leaf, seed: leaf + coefficient * seed, value, tangent)
        )
    return tuple(out)


worst_gap = 0.0
worst_index = 0
for index, (left, right) in enumerate(
    zip(
        jax.tree.leaves(hands[1]),
        jax.tree.leaves(truth),
        strict=True,
    )
):
    gap = float(np.max(np.abs(np.asarray(left) - np.asarray(right))))
    if gap > worst_gap:
        worst_gap, worst_index = gap, index
print("worst leaf", worst_index, "gap", worst_gap, flush=True)

base = tuple(value for value, _ in INPUTS)
for epsilon in (1e-4, 1e-5, 1e-6, 1e-7):
    plus = primal(*scaled(INPUTS, epsilon))
    minus = primal(*scaled(INPUTS, -epsilon))
    estimate = np.asarray((plus - minus) / (2.0 * epsilon))
    target = np.asarray(jax.tree.leaves(truth)[worst_index])
    hand_value = np.asarray(jax.tree.leaves(hands[1])[worst_index])
    print(
        f"eps={epsilon:.0e} fd={np.nanmax(estimate):.6e} "
        f"jvp={np.nanmax(target):.6e} hand={np.nanmax(hand_value):.6e} "
        f"fd-jvp={np.nanmax(np.abs(estimate - target)):.3e} "
        f"fd-hand={np.nanmax(np.abs(estimate - hand_value)):.3e}",
        flush=True,
    )


shift_value = np.asarray(INPUTS[1][0])
error = np.abs(np.asarray(hands[1]) - np.asarray(truth)) / np.maximum(
    np.abs(np.asarray(truth)), 1e-300
)
near_mask = shift_value <= 0.25
for label, mask in (
    ("near (shift<=0.25)", near_mask),
    ("far (shift>0.25)", ~near_mask),
):
    if np.any(mask):
        print(
            f"{label}: n={int(mask.sum())} worst={float(np.nanmax(error[mask])):.3e} "
            f"over1e-9={int(np.sum(error[mask] > 1e-9))} "
            f"shift range {float(shift_value[mask].min()):.3e}..{float(shift_value[mask].max()):.3f}",
            flush=True,
        )
failing = np.nonzero(error > 1e-9)[0]
print(
    "failing shift span",
    float(shift_value[failing].min()), float(shift_value[failing].max()),
    "worst shift", float(shift_value[int(np.argmax(error))]),
    "worst error", float(np.nanmax(error)),
    flush=True,
)
