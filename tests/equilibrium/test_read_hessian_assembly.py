"""Assemble flux curvature from one polygon reduction and Maxwell identities."""

# ruff: noqa: E402
from nova.jax.config import configure_dtypes

configure_dtypes()

from functools import wraps
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from nova.biot import polygonanalytic as kernel
from nova.equilibrium import topology
from tests.equilibrium.test_topology_read import (
    _analytic_inputs,
    _kernel_backed_field,
    _realised_hex_geometry,
)

assert jax.config.jax_enable_x64 is True


@pytest.fixture(scope="module")
def carrier():
    oracle, total, wall, _, _ = _analytic_inputs("diverted")
    geometry = _realised_hex_geometry(wall, 24)
    field = _kernel_backed_field("diverted", oracle, total, geometry)
    return field.coupling, field.moments, geometry


def test_field_evaluation_has_one_packed_kernel(carrier, monkeypatch):
    coupling, moments, _ = carrier
    calls = []
    original = kernel._packed_analytic_moments_primal

    @wraps(original)
    def attributed(*args, **kwargs):
        name = f"packed_instance_{len(calls)}"
        calls.append(name)
        with jax.named_scope(name):
            return original(*args, **kwargs)

    jax.clear_caches()
    monkeypatch.setattr(kernel, "_packed_analytic_moments_primal", attributed)
    try:
        lowered = jax.jit(lambda point, c, m: c.evaluate(point, m)).lower(
            jnp.array([3.15, 0.23]), coupling, moments
        )
        hlo = lowered.compiler_ir("hlo").as_hlo_module().to_string()
        instructions = [
            line
            for line in hlo.splitlines()
            if re.match(r"\s*(?:ROOT )?%\S+ =", line) and "packed_instance_" in line
        ]
        markers = set(re.findall(r"packed_instance_\d+", "\n".join(instructions)))
        assert len(instructions) > 1000, "counter must see the polygon reduction"
        print(
            f"HESSIAN_LOWERING instances={len(markers)} "
            f"trace_calls={len(calls)} kernel_instructions={len(instructions)}"
        )
        assert len(markers) == 1
        assert len(calls) == 1
    finally:
        jax.clear_caches()


def _generic_targets(geometry):
    polygons = [
        Polygon(np.asarray(vertices)[: int(count)])
        for vertices, count in zip(
            geometry.vertices, geometry.vertex_count, strict=True
        )
    ]
    coordinates = np.concatenate([np.asarray(p.exterior.coords) for p in polygons])
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    random = np.random.default_rng(719)
    points = []
    while len(points) < 200:
        point = random.uniform(lower - 0.1, upper + 0.1)
        if min(p.boundary.distance(Point(point)) for p in polygons) < 1e-4:
            continue
        if np.min(abs(coordinates[:, 1] - point[1])) <= 2e-7:
            continue
        points.append(point)
    interior = sum(any(p.contains(Point(point)) for p in polygons) for point in points)
    assert 0 < interior < 200
    print(f"HESSIAN_TARGETS total=200 interior={interior} exterior={200 - interior}")
    return jnp.asarray(np.array(points))


@pytest.mark.slow
@pytest.mark.timeout(18000)
def test_assembled_hessian_matches_differentiation(carrier):
    coupling, moments, geometry = carrier
    points = _generic_targets(geometry)
    print(f"MEASUREMENT_MODULE={Path(topology.__file__).resolve()}")
    print(f"MEASUREMENT_CWD={Path.cwd().resolve()}")
    evaluate = jax.jit(lambda point, c, m: c.evaluate(point, m))
    actual = jax.tree.map(
        lambda *rows: np.stack(rows),
        *(evaluate(point, coupling, moments) for point in points),
    )

    def gradient(point):
        return coupling.value_gradient(point, moments)[1]

    differentiated = jax.vmap(jax.jacfwd(gradient))
    value_gradient = jax.vmap(lambda point: coupling.value_gradient(point, moments))
    # Eager primitive dispatch avoids compiling the differentiated mega-program.
    # Fixed-size target batches bound the reference's working set while sharing
    # primitive dispatch. The production read's compile is measured separately.
    with jax.disable_jit():
        references, values, gradients = [], [], []
        for start in range(0, len(points), 8):
            batch = points[start : start + 8]
            references.append(np.asarray(differentiated(batch)))
            value, grad = value_gradient(batch)
            values.append(np.asarray(value))
            gradients.append(np.asarray(grad))
            error = abs(actual.hessian[start : start + len(batch)] - references[-1])
            scale = np.max(abs(references[-1]), axis=(1, 2))
            relative = error / scale[:, None, None]
            worst = np.unravel_index(np.argmax(relative), relative.shape)
            print(
                f"HESSIAN_REFERENCE completed_targets={start + len(batch)} "
                f"maximum_relative={relative[worst]:.17g} "
                f"worst_target={np.asarray(batch[worst[0]]).tolist()}",
                flush=True,
            )
        reference = np.concatenate(references)
        values, gradients = np.concatenate(values), np.concatenate(gradients)
    assert np.isfinite(reference).all() and np.isfinite(actual.hessian).all()
    scale = np.max(abs(reference), axis=(1, 2))
    assert np.all(scale > 0)
    maximum = float(np.max(abs(actual.hessian - reference) / scale[:, None, None]))
    print(f"HESSIAN_AGREEMENT targets=200 maximum_relative={maximum:.17g} bound=1e-9")
    assert maximum <= 1e-9
    value_scale = abs(values)
    gradient_scale = np.max(abs(gradients), axis=1)
    assert np.all(value_scale > 0) and np.all(gradient_scale > 0)
    value_relative = float(np.max(abs(actual.value - values) / value_scale))
    gradient_relative = float(
        np.max(np.max(abs(actual.gradient - gradients), axis=1) / gradient_scale)
    )
    print(
        f"VALUE_AGREEMENT targets=200 "
        f"maximum_relative={value_relative:.17g} bound=1e-10"
    )
    print(
        f"GRADIENT_AGREEMENT targets=200 "
        f"maximum_relative={gradient_relative:.17g} bound=1e-10"
    )
    assert value_relative <= 1e-10
    assert gradient_relative <= 1e-10
    np.testing.assert_array_equal(actual.hessian[:, 0, 1], actual.hessian[:, 1, 0])
