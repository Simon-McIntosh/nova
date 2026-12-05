"""Locate the component and the intermediate where the edge_terms tangent departs.

Runs under JIT by default, because the departure is a compiled-arrangement difference;
COMPARE_NO_JIT=1 evaluates the same measurements eagerly.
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
import test_edge_term_tangents as edge_tests  # noqa: E402

JIT = (lambda f: f) if os.environ.get("COMPARE_NO_JIT") else jax.jit
NODES = edge_tests.NODES
tangent, primal, primals, tangents = edge_tests.CASES["edge_terms"]
COMPONENTS = ("flux", "radial", "vertical")

got = JIT(lambda p, t: tangent(p, t))(primals, tangents)
expected = JIT(lambda p, t: jax.jvp(primal, p, t))(primals, tangents)
errors = np.asarray(edge_tests._normwise(got[1], expected[1]))
worst = int(np.argmax(errors))
order = [int(i) | 0 for i in np.argsort(errors)[::-1][:6]]
print(f"WORST sample={worst} error={errors[worst]:.3e}")
print("TOP", [(i, float(errors[i])) for i in order], flush=True)


def leafwise(left, right, index):
    rows = []
    for name, a, b in zip(COMPONENTS, jax.tree.leaves(left), jax.tree.leaves(right)):
        a = np.asarray(a)[index]
        b = np.asarray(b)[index]
        scale = np.maximum(np.abs(b), 1e-300)
        rows.append(
            (name, float(np.max(np.abs(a - b) / scale)), float(np.max(np.abs(b))))
        )
    return rows


for index in order[:3]:
    print(f"--- sample {index}")
    for name, error, magnitude in leafwise(got[1], expected[1], index):
        print(
            f"  {name}: relative={error:.3e} reference_magnitude={magnitude:.3e}",
            flush=True,
        )


def pick(tree, index):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf)[index][None], tree)


def hand_intermediates(args, d_args):
    r, z, edge = args[:3]
    t_r, t_z, t_edge = d_args[:3]
    vertex, d_vertex = polygonanalytic._vertex_tangent(
        r, z, *edge[:2], t_r, t_z, *t_edge[:2], NODES, residual=True, xp=jnp
    )
    return (
        (vertex.level, d_vertex["level"]),
        (vertex.offset, d_vertex["offset"]),
        (vertex.radius, d_vertex["radius"]),
        (vertex.ring_residual, d_vertex["ring_residual"]),
    )


def ad_intermediates(args):
    r, z, edge = args[:3]
    vertex = polygonanalytic._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
    return (vertex.level, vertex.offset, vertex.radius, vertex.ring_residual)


hand_program = JIT(hand_intermediates)
ad_program = JIT(lambda a, d: jax.jvp(ad_intermediates, (a,), (d,)))
NAMES = ("level", "offset", "radius", "ring_residual")


def relative(left, right):
    worst = 0.0
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        a, b = np.ravel(np.asarray(a)), np.ravel(np.asarray(b))
        with np.errstate(divide="ignore", invalid="ignore"):
            worst = max(
                worst, float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
            )
    return worst


for index in order[:3]:
    args, d_args = pick(primals, index), pick(tangents, index)
    hand = hand_program(args, d_args)
    ad_value, ad_tangent = ad_program(args, d_args)
    print(f"--- sample {index} intermediates")
    for name, (hand_value, hand_tangent), ad_v, ad_t in zip(
        NAMES, hand, ad_value, ad_tangent, strict=True
    ):
        print(
            f"  {name}: value_rel={relative(hand_value, ad_v):.3e} "
            f"tangent_rel={relative(hand_tangent, ad_t):.3e}",
            flush=True,
        )


def hand_halves(args, d_args):
    r, z, edge = args[:3]
    t_r, t_z, t_edge = d_args[:3]
    vertex, d_vertex = polygonanalytic._vertex_tangent(
        r, z, *edge[:2], t_r, t_z, *t_edge[:2], NODES, residual=True, xp=jnp
    )
    part, d_part = polygonanalytic._edge_tangent(
        r, z, edge, t_r, t_z, t_edge, NODES, xp=jnp
    )
    integ = polygonanalytic._edge_integrands_tangent(part, d_part, vertex, d_vertex)
    corner = polygonanalytic._arsinh_terms_tangent(vertex, d_vertex)
    return integ, corner


def ad_halves(args):
    r, z, edge = args[:3]
    vertex = polygonanalytic._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
    edge_value = polygonanalytic._Edge(r, z, edge, NODES, xp=jnp)
    return edge_value.terms(vertex), vertex.arsinh_terms()


hand_halves_program = JIT(hand_halves)
ad_halves_program = JIT(lambda a, d: jax.jvp(ad_halves, (a,), (d,)))

print("=== halves at the widest samples")
for index in order[:3]:
    args, d_args = pick(primals, index), pick(tangents, index)
    integ, corner = hand_halves_program(args, d_args)
    ad_value, ad_tangent = ad_halves_program(args, d_args)
    print(f"--- sample {index}")
    for half, (hand_value, hand_tangent), ad_v, ad_t in zip(
        ("integrands", "arsinh"), (integ, corner), ad_value, ad_tangent, strict=True
    ):
        print(
            f"  {half}: value_rel={relative(hand_value, ad_v):.3e} "
            f"tangent_rel={relative(hand_tangent, ad_t):.3e}",
            flush=True,
        )
        for name, a, b in zip(
            COMPONENTS, jax.tree.leaves(hand_tangent), jax.tree.leaves(ad_t)
        ):
            a = np.ravel(np.asarray(a))
            b = np.ravel(np.asarray(b))
            scale = np.maximum(np.abs(b), 1e-300)
            print(
                f"    {name}: tangent_rel={float(np.max(np.abs(a - b) / scale)):.3e} "
                f"ad={float(b[0]):.6e} hand={float(a[0]):.6e}",
                flush=True,
            )
