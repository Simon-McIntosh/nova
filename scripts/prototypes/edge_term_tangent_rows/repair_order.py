"""Find the arithmetic ordering of the paired-arsinh derivative that matches AD.

Builds the 64-node quadrature at one sample and reports, for each candidate
expression of ``d(2 atanh q)``, how many nodes differ in their last bits from
``jax.jvp`` of the same value call.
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
QUARTER = pa.QUARTER
_, _, primals, tangents = edge_tests.CASES["edge_terms"]
INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 3582


def pick(tree, index):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf)[index][None], tree)


args, dargs = pick(primals, INDEX), pick(tangents, INDEX)
r, z, edge = args[:3]
d_r, d_z, d_edge = dargs[:3]
node, weights = pa._rule(64)
cosine = jnp.cos(QUARTER * (node + 1.0))


def chain(r, z, edge):
    vertex = pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
    rr, uu, cc = (v.column() for v in pa._small_corner_geometry(vertex))
    minus = (uu * uu + (rr - cc) ** 2 + 2 * rr * cc * (1 - cosine)).root(jnp)
    plus = (uu * uu + (rr + cc) ** 2 - 2 * rr * cc * (1 - cosine)).root(jnp)
    quotient = 2 * cc / (minus + plus)
    return 2 * jnp.arctanh(quotient.value)


ad_value, ad_tangent = jax.jvp(chain, (r, z, edge), (d_r, d_z, d_edge))

vertex = pa._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
d_vertex = pa._vertex_tangent(
    r, z, *edge[:2], d_r, d_z, *d_edge[:2], NODES, residual=True, xp=jnp
)[1]
r_col, u_col, cr_col = (v.column() for v in pa._small_corner_geometry(vertex, d_vertex))
minus = (u_col * u_col + (r_col - cr_col) ** 2 + 2 * r_col * cr_col * (1 - cosine)).root(jnp)
plus = (
    u_col * u_col + (r_col + cr_col) ** 2 - 2 * r_col * cr_col * (1 - cosine)
).root(jnp)
quotient = 2 * cr_col / (minus + plus)
q, qt = quotient.value, quotient.tangent
d = 1 - q * q

candidates = {
    "(2qt)/d": (2 * qt) / d,
    "2*(qt/d)": 2 * (qt / d),
    "(2qt)*(1/d)": (2 * qt) * (1 / d),
    "qt*(2/d)": qt * (2 / d),
    "qt*(1/d)*2": (qt * (1 / d)) * 2,
    "(qt/d)*2": (qt / d) * 2,
    "2*qt*(1/d)": 2 * qt * (1 / d),
    "jax:2*((1/(1+q))*(qt/(1-q)))": 2 * ((1 / (1 + q)) * (qt / (1 - q))),
    "jax_noscale": (1 / (1 + q)) * (qt / (1 - q)),
}
print("nodes:", int(np.size(np.asarray(ad_tangent))))
for name, value in candidates.items():
    value = np.asarray(value)
    bad = int(np.count_nonzero((value != np.asarray(ad_tangent)).ravel()))
    worst = float(np.max(np.abs(value - np.asarray(ad_tangent))))
    print(f"  {name}: mismatched_nodes={bad} worst_gap={worst:+.3e}")