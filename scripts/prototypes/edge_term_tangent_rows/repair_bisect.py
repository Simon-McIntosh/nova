"""Bisect the small-corner arsinh tangent chain at one sample.

Prints hand and ``jax.jvp`` values for each stage from the geometry through the
quadrature, so the first stage that differs in its last bits is named.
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
_, _, primals, tangents = edge_tests.CASES["edge_terms"]
INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 3582
QUARTER = pa.QUARTER


def pick(tree, index):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf)[index][None], tree)


args, dargs = pick(primals, INDEX), pick(tangents, INDEX)
r, z, edge = args[:3]
d_r, d_z, d_edge = dargs[:3]
vertex = pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
d_vertex = pa._vertex_tangent(
    r, z, *edge[:2], d_r, d_z, *d_edge[:2], NODES, residual=True, xp=jnp
)[1]
node, weights = pa._rule(64)
cosine = jnp.cos(QUARTER * (node + 1.0))
rule = 0.5 * QUARTER * weights


def stage(name, hand, ad):
    hand, ad = np.asarray(hand), np.asarray(ad)
    print(
        f"  {name}: equal={hand.tobytes() == ad.tobytes()}"
        f" gap={float(np.max(np.abs(hand - ad))):+.3e}"
        f" hand={float(np.ravel(hand)[0]):+.17e}"
        f" ad={float(np.ravel(ad)[0]):+.17e}"
    )


# geometry as the hand forms it
hand_scalars = pa._small_corner_geometry(vertex, d_vertex)
r_col, u_col, cr_col = (v.column() for v in hand_scalars)
minus = (u_col * u_col + (r_col - cr_col) ** 2 + 2 * r_col * cr_col * (1 - cosine)).root(jnp)
plus = (
    u_col * u_col + (r_col + cr_col) ** 2 - 2 * r_col * cr_col * (1 - cosine)
).root(jnp)
quotient = 2 * cr_col / (minus + plus)
d_paired = (2 * quotient.tangent) * (1 / (1 - quotient.value**2))


def value_chain(r, z, edge):
    vertex = pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
    rr, uu, cc = (v.column() for v in pa._small_corner_geometry(vertex))
    m = (uu * uu + (rr - cc) ** 2 + 2 * rr * cc * (1 - cosine)).root(jnp)
    p = (uu * uu + (rr + cc) ** 2 - 2 * rr * cc * (1 - cosine)).root(jnp)
    q = 2 * cc / (m + p)
    paired = 2 * jnp.arctanh(q.value)
    return m.value, p.value, q.value, paired


ad = jax.jvp(value_chain, (r, z, edge), (d_r, d_z, d_edge))
stage("minus value", minus.value, ad[0][0])
stage("plus value", plus.value, ad[0][1])
stage("quotient value", quotient.value, ad[0][2])
stage("paired value", 2 * jnp.arctanh(quotient.value), ad[0][3])
stage("d_minus", minus.tangent, ad[1][0])
stage("d_plus", plus.tangent, ad[1][1])
stage("d_quotient", quotient.tangent, ad[1][2])
stage("d_paired", d_paired, ad[1][3])

# the quadrature itself, with the AD paired tangent fed in
stage(
    "first(hand d)",
    (d_paired * cosine**2) @ rule,
    (ad[1][3] * cosine**2) @ rule,
)
stage("first(ad d)", (ad[1][3] * cosine**2) @ rule, (ad[1][3] * cosine**2) @ rule)
stage("residual(hand d)", d_paired @ rule, (((2 * quotient.value * 0 + 1) * 0) + 0) * 0 + (ad[1][3] @ rule))
stage("residual(ad d)", ad[1][3] @ rule, ad[1][3] @ rule)