"""Name the first intermediate quantity at which the present primal departs.

The present and pinned base primals are evaluated eagerly (no JIT) on the test's
own construction domain, one shared intermediate at a time, so a departure is
reported at the quantity where it first appears rather than at the returned term.
"""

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

BASE = edge_tests.BASE
BASE_CHANNEL = edge_tests.BASE_CHANNEL
NODES = edge_tests.NODES

extended, _ = edge_tests.CASES["edge_integrands"][-2:]
radius, height, edge, expansion_r, target_z = extended
r, z = jnp.asarray(radius), jnp.asarray(height)
edge = tuple(jnp.asarray(v) for v in edge)

present_vertex = polygonanalytic._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
base_vertex = BASE._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
base_vertex.channel.__class__ = BASE_CHANNEL.Channel
present_edge = polygonanalytic._Edge(r, z, edge, NODES, xp=jnp)
base_edge = BASE._Edge(r, z, edge, NODES, xp=jnp)


def flat(value):
    return [np.asarray(leaf) for leaf in jax.tree.leaves(value)]


def compare(label, present, base):
    left, right = flat(present), flat(base)
    if len(left) != len(right) or any(
        a.shape != b.shape for a, b in zip(left, right, strict=True)
    ):
        print(f"{label}: SHAPE present={[a.shape for a in left]} base={[a.shape for a in right]}")
        return
    bits = all(a.tobytes() == b.tobytes() for a, b in zip(left, right, strict=True))
    error = 0.0
    for a, b in zip(left, right, strict=True):
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.maximum(np.abs(b), 1e-300)
        error = max(error, float(np.nanmax(np.abs(a - b) / scale)))
    over = sum(
        int(np.sum(np.abs(a - b) > 1e-9 * np.maximum(np.abs(b), 1e-300)))
        for a, b in zip(left, right, strict=True)
    )
    print(f"{label}: bits={bits} max_relative={error:.3e} over_1e-9={over}")


for name in (
    "radius",
    "slope",
    "squared_slope",
    "axial_slope",
    "plane_offset",
    "plane_radius_value",
    "plane_radius",
    "plane_squared",
    "edge_slope",
    "edge_slope_over_radius",
):
    compare(f"edge.{name}", getattr(present_edge, name), getattr(base_edge, name))
for name in (
    "radius",
    "level",
    "offset",
    "radius_sum",
    "span",
    "cosine",
    "ring",
    "ring_squared",
    "edge_radius",
    "parameter",
    "parameter_complement",
    "one",
):
    compare(f"vertex.{name}", getattr(present_vertex, name), getattr(base_vertex, name))

compare("vertex.moments", present_vertex.moments, base_vertex.moments)
compare("vertex.root_moments", present_vertex.root_moments, base_vertex.root_moments)
compare("vertex.arsinh_terms", present_vertex.arsinh_terms(), base_vertex.arsinh_terms())
compare(
    "second_residual",
    present_edge._second_residual(present_vertex),
    base_edge._second_residual(base_vertex),
)
present_terms = present_edge.terms(present_vertex)
base_terms = base_edge.terms(base_vertex)
for index, name in enumerate(("terms.flux", "terms.radial", "terms.vertical")):
    compare(name, present_terms[index], base_terms[index])
present_flux = present_edge.flux_and_moment_terms(present_vertex, expansion_r, target_z)
base_flux = base_edge.flux_and_moment_terms(base_vertex, expansion_r, target_z)
for index, name in enumerate(("flux_moments.base", "flux_moments.radial", "flux_moments.vertical")):
    compare(name, present_flux[index], base_flux[index])
compare(
    "plane_split",
    present_vertex.split(present_edge.plane_squared),
    base_vertex.split(base_edge.plane_squared),
)