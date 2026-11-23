"""Bisect the commit that first changes ``_Vertex.arsinh_terms`` after the pin."""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "biot"))

from nova.jax.config import configure_dtypes

configure_dtypes()

import test_edge_term_tangents as et  # noqa: E402
from tangent_identity import load_base_module  # noqa: E402

PIN = "716d859f0b501797e28849ec8878f0243de80cb1"
REVISIONS = sys.argv[1:]
NODES = et.NODES
extended = et.CASES["edge_terms"][-2]
radius, height, edge, _, _ = extended
r, z = jnp.asarray(radius), jnp.asarray(height)
edge = tuple(jnp.asarray(value) for value in edge)


def terms_of(module):
    vertex = module._Vertex(r, z, *edge[:2], NODES, residual=True, xp=jnp)
    return np.stack([np.asarray(v) for v in vertex.arsinh_terms()])


reference = terms_of(et.BASE)
print("pin loaded", reference.shape, flush=True)
for revision in REVISIONS:
    module = load_base_module(
        "nova/biot/polygonanalytic.py", revision, module_name=f"rev_{revision[:8]}"
    )
    values = terms_of(module)
    same = np.array_equal(values, reference)
    scale = np.abs(reference)
    relative = np.where(
        scale > 0.0,
        np.abs(values - reference) / np.where(scale > 0.0, scale, 1.0),
        0.0,
    )
    flat = int(np.argmax(np.nan_to_num(relative, nan=-1.0)))
    where = np.unravel_index(flat, relative.shape)
    print(
        f"{revision[:9]} bits={same} worst={float(np.nanmax(relative)):.3e} at={where}",
        flush=True,
    )