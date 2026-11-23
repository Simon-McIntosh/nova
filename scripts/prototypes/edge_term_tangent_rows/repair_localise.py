"""Name the half and component where the edge_terms tangent departs from AD.

Runs the test's own case under ``jax.jit`` (the lane the row is measured on),
finds the worst sample, then compares each half's hand tangent with ``jax.jvp``
of the same value call, also under ``jax.jit``.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))

import jax  # noqa: E402
from jax import numpy as jnp  # noqa: E402

from nova.jax.config import configure_dtypes  # noqa: E402

configure_dtypes()
assert jax.config.jax_enable_x64 is True

import nova.biot.polygonanalytic as pa  # noqa: E402
import test_edge_term_tangents as edge_tests  # noqa: E402

NODES = edge_tests.NODES
tangent, primal, primals, tangents = edge_tests.CASES["edge_terms"]
COMPONENTS = ("flux", "radial", "vertical")

got = jax.jit(tangent)(primals, tangents)
expected = jax.jit(lambda p, t: jax.jvp(primal, p, t))(primals, tangents)
errors = np.asarray(edge_tests._normwise(got[1], expected[1]))
worst = int(np.argmax(errors))
print(f"WORST sample={worst} error={errors[worst]:.3e}", flush=True)
order = [int(i) for i in np.argsort(errors)[::-1][:4]]
print("TOP", [(i, float(errors[i])) for i in order], flush=True)


def pick(tree, index):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf)[index][None], tree)


def halves(r, z, edge):
    vertex = pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
    back = pa._Edge(r, z, edge, NODES, xp=jnp)
    return back.terms(vertex), vertex.arsinh_terms()


def hand_halves(r, z, edge, d_r, d_z, d_edge):
    vertex, d_vertex = pa._vertex_tangent(
        r, z, *edge[:2], d_r, d_z, *d_edge[:2], NODES, residual=True, xp=jnp
    )
    part, d_part = pa._edge_tangent(r, z, edge, d_r, d_z, d_edge, NODES, xp=jnp)
    _, tangent = pa._edge_integrands_tangent(part, d_part, vertex, d_vertex)
    _, corner = pa._arsinh_terms_tangent(vertex, d_vertex)
    return tuple(tangent), tuple(corner)


def relative(left, right):
    left, right = np.asarray(left), np.asarray(right)
    scale = np.where(right == 0.0, 1.0, np.abs(right))
    return float(np.max(np.abs(left - right) / scale))


ad_program = jax.jit(lambda a, d: jax.jvp(halves, a, d))
hand_program = jax.jit(hand_halves)

for index in order:
    args = pick(primals, index)
    dargs = pick(tangents, index)
    r, z, edge = args[:3]
    d_r, d_z, d_edge = dargs[:3]
    _, ad_tangent = ad_program((r, z, edge), (d_r, d_z, d_edge))
    hand_integrands, hand_corner = hand_program(r, z, edge, d_r, d_z, d_edge)
    ad_integrands, ad_arsinh = ad_tangent
    print(f"--- sample {index} row error={errors[index]:.3e}")
    for k, name in enumerate(COMPONENTS):
        print(
            f"  {name}: integrands {relative(hand_integrands[k], ad_integrands[k]):.3e}"
            f" arsinh {relative(hand_corner[k], ad_arsinh[k]):.3e}"
            f" ad_i={float(np.asarray(ad_integrands[k])):.9e}"
            f" ad_a={float(np.asarray if False else np.asarray(ad_arsinh[k])):.9e}"
        )
    print(flush=True)