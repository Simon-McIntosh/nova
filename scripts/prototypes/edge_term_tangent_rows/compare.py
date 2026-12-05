"""Locate where an edge-term hand tangent departs from its primal's derivative.

Each identity family is evaluated three ways on the same sample points: the hand
tangent, ``jax.jvp of the present primal`` and ``jax.jvp`` of the base revision's
primal.  A family whose hand tangent departs from the present primal's derivative
carries a kernel defect; a family that agrees with the present primal but not the
base primal has moved under an intended primal change.
"""

import os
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

import nova.biot.polygonanalytic as polygonanalytic  # noqa: E402
from tangent_identity import load_base_module  # noqa: E402

BASE_REVISION = "716d859f0b501797e28849ec8878f0243de80cb1"
SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 256
NODES = 128

import nova.biot.momentchannel as momentchannel  # noqa: E402

BASE = load_base_module("nova/biot/polygonanalytic.py", BASE_REVISION)
BASE_CHANNEL = load_base_module("nova/biot/momentchannel.py", BASE_REVISION)

import test_edge_term_tangents as edge_tests  # noqa: E402

extended, d_extended = edge_tests.CASES["edge_integrands"][-2:]
total = len(extended[0])
SAMPLES = min(total, int(sys.argv[1]) if len(sys.argv) > 1 else total)
if SAMPLES != total:
    selector = np.linspace(0, total - 1, SAMPLES).astype(int)
    extended = (
        extended[0][selector],
        extended[1][selector],
        tuple(v[selector] for v in extended[2]),
        extended[3][selector],
        extended[4][selector],
    )
    d_extended = (
        d_extended[0][selector],
        d_extended[1][selector],
        tuple(v[selector] for v in d_extended[2]),
        d_extended[3][selector],
        d_extended[4][selector],
    )
extended = tuple(
    jnp.asarray(v) if not isinstance(v, tuple) else tuple(jnp.asarray(u) for u in v)
    for v in extended
)
d_extended = tuple(
    jnp.asarray(v) if not isinstance(v, tuple) else tuple(jnp.asarray(u) for u in v)
    for v in d_extended
)


def present_primal(name):
    def primal(*p):
        vertex = polygonanalytic._Vertex(
            *p[:2], *p[2][:2], NODES, residual=True, xp=jnp
        )
        edge = polygonanalytic._Edge(*p[:3], NODES, xp=jnp)
        if name == "edge_integrands":
            return edge.terms(vertex)
        if name == "flux_and_moment_terms":
            return edge.flux_and_moment_terms(vertex, p[3], p[4])
        if name == "edge_terms":
            return tuple(
                a + b
                for a, b in zip(
                    edge.terms(vertex), vertex.arsinh_terms(), strict=True
                )
            )
        raise KeyError(name)

    return primal


def base_primal(name):
    def primal(*p):
        vertex = BASE._Vertex(*p[:2], *p[2][:2], NODES, residual=True, xp=jnp)
        vertex.channel.__class__ = BASE_CHANNEL.Channel
        edge = BASE._Edge(*p[:3], NODES, xp=jnp)
        if name == "edge_integrands":
            return edge.terms(vertex)
        if name == "flux_and_moment_terms":
            return edge.flux_and_moment_terms(vertex, p[3], p[4])
        if name == "edge_terms":
            return tuple(
                a + b
                for a, b in zip(
                    edge.terms(vertex), vertex.arsinh_terms(), strict=True
                )
            )
        raise KeyError(name)

    return primal


def hand(name):
    def tangent(p, t):
        edge, d_edge = polygonanalytic._edge_tangent(*p[:3], *t[:3], NODES, xp=jnp)
        vertex, d_vertex = polygonanalytic._vertex_tangent(
            *p[:2], *p[2][:2], *t[:2], *t[2][:2], NODES, residual=True, xp=jnp
        )
        if name == "edge_integrands":
            return polygonanalytic._edge_integrands_tangent(
                edge, d_edge, vertex, d_vertex
            )
        if name == "flux_and_moment_terms":
            return polygonanalytic._edge_flux_and_moment_terms_tangent(
                edge, d_edge, vertex, d_vertex, p[3], t[3], p[4], t[4]
            )
        if name == "edge_terms":
            return polygonanalytic._edge_terms_tangent(
                *p[:3], *t[:3], 0, NODES, xp=jnp
            )
        raise KeyError(name)

    return tangent


JIT = jax.jit if not os.environ.get("COMPARE_NO_JIT") else (lambda f: f)


def truncated_product(left, d_left, right, d_right):
    """Drop the right factor's product-rule term, as the test's negative control does."""
    if d_left is None:
        return None if d_right is None else 0.0 * d_right
    return d_left * right


def relative(got, reference):
    worst = 0.0
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(reference), strict=True):
        a, b = np.asarray(a), np.asarray(b)
        scale = np.maximum(np.abs(b), 1e-300)
        worst = max(worst, float((np.abs(a - b) / scale).max()))
    return worst


def bits_equal(left, right):
    return all(
        np.asarray(a).tobytes() == np.asarray(b).tobytes()
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True)
    )


NAMES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["edge_integrands", "flux_and_moment_terms", "edge_terms"]
for name in NAMES:
    present_value = JIT(lambda p, t: present_primal(name)(*p))(
        extended, d_extended
    )
    pinned_value = JIT(lambda p, t: base_primal(name)(*p))(
        extended, d_extended
    )
    present_tangent = JIT(
        lambda p, t: jax.jvp(present_primal(name), p, t)
    )(extended, d_extended)[1]
    pinned_tangent = JIT(
        lambda p, t: jax.jvp(base_primal(name), p, t)
    )(extended, d_extended)[1]
    print(
        f"{name}: present_vs_pinned_primal_bits="
        f"{bits_equal(present_value, pinned_value)} "
        f"primal_vs_pinned_relative={relative(present_value, pinned_value):.3e} "
        f"jvp_present_vs_pinned={relative(present_tangent, pinned_tangent):.3e} "
        f"tangents_present_vs_pinned={relative(present_tangent, pinned_tangent):.3e}"
    )
    if name == "edge_terms":
        tangent = hand(name)
        got = JIT(tangent)(extended, d_extended)
        original = polygonanalytic._product_tangent
        polygonanalytic._product_tangent = truncated_product
        truncated = JIT(tangent)(extended, d_extended)
        polygonanalytic._product_tangent = original
        print(
            f"  hand_primal_bits_vs_present={bits_equal(got[0], present_value)} "
            f"hand_vs_present_jvp={relative(got[1], present_tangent):.3e} "
            f"truncated_vs_present_jvp={relative(truncated[1], present_tangent):.3e}"
        )
        continue
    tangent = hand(name)
    got = JIT(tangent)(extended, d_extended)
    errors = [
        [
            np.abs(np.asarray(a) - np.asarray(b))
            / np.maximum(np.abs(np.asarray(b)), 1e-300)
            for a, b in zip(jax.tree.leaves(got[1]), jax.tree.leaves(present_tangent), strict=True)
        ]
    ]
    per_sample = np.max(np.stack([e.max(axis=tuple(range(1, e.ndim))) for e in errors[0]]), axis=0)
    failing = np.flatnonzero(per_sample > 1e-9)
    blocks = {
        "uniform": int(np.sum(failing < 5000)),
        "vertical": int(np.sum((failing >= 5000) & (failing < 6000))),
        "near-end-0": int(np.sum((failing >= 6000) & (failing < 7000))),
        "near-end-1": int(np.sum((failing >= 7000) & (failing < 8000))),
        "near-mid": int(np.sum((failing >= 8000) & (failing < 9000))),
        "rest": int(np.sum(failing >= 9000)),
    }
    print(
        f"  hand_primal_bits_vs_present={bits_equal(got[0], present_value)} "
        f"hand_vs_present_jvp={relative(got[1], present_tangent):.3e} "
        f"hand_vs_pinned_jvp={relative(got[1], pinned_tangent):.3e} "
        f"failing_samples={failing.size} blocks={blocks} "
        f"per_component={[float(e.max()) for e in errors[0]]}"
    )