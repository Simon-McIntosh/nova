"""Compare a reduced moment-row request against the nine-row result.

A reduced request runs a different traced program from the full one, so this
separates the selection rule from code generation: it reports the largest
absolute and relative difference between each selected row and the row the
nine-row call returns, on the same arguments, near a section and far from it.

    python row_identity.py <targets> <sources>
"""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np

from flux_share import as_device, geometry
from nova.biot.polygonanalytic import (
    MOMENT_ROW_NAMES,
    _conditioned_flux_moments,
    packed_analytic_moments,
)

FLUX = ("Psi", "PsiR", "PsiZ")
CONDUCTOR = ("Psi", "Br", "Bz")


def timed(function, arguments) -> float:
    """Return one call's wall, with the device result read back."""
    import time

    clock = time.perf_counter()
    jax.block_until_ready(function(*arguments))
    return time.perf_counter() - clock


def report(label: str, selected: tuple, full: tuple, names: tuple[str, ...]) -> None:
    for name, got in zip(names, selected, strict=True):
        row = MOMENT_ROW_NAMES.index(name)
        expected = full[row]
        difference = float(np.max(np.abs(np.asarray(got) - np.asarray(expected))))
        scale = float(np.max(np.abs(np.asarray(expected))))
        print(
            f"ROW {label} {name} max_abs_diff={difference:.3e} "
            f"max_abs_value={scale:.3e} relative={difference / scale:.3e}",
            flush=True,
        )


def main(argv: list[str]) -> int:
    n_target, n_source = int(argv[1]), int(argv[2])
    print(f"ROW device={jax.devices()} backend={jax.default_backend()}", flush=True)
    full = jax.jit(lambda *a: jnp.stack(packed_analytic_moments(jnp, *a)))
    flux = jax.jit(
        lambda *a: jnp.stack(packed_analytic_moments(jnp, *a, components=FLUX))
    )
    conductor = jax.jit(
        lambda *a: jnp.stack(packed_analytic_moments(jnp, *a, components=CONDUCTOR))
    )
    conditioned = jax.jit(lambda *a: jnp.stack(_conditioned_flux_moments(jnp, *a)))
    for label, offset in (("near", 0.0), ("far", 10.0)):
        arguments = as_device(geometry(n_target, n_source, offset))
        reference = full(*arguments)
        report(label, flux(*arguments), reference, FLUX)
        report(label, conductor(*arguments), reference, CONDUCTOR)
        report(label, conditioned(*arguments[:7]), reference, FLUX)
        for name, function in (
            ("nine", full),
            ("flux", flux),
            ("conductor", conductor),
        ):
            elapsed = float(np.median([timed(function, arguments) for _ in range(3)]))
            print(
                f"TIME {label} {name} seconds={elapsed:.4f} "
                f"pairs={n_target * n_source}",
                flush=True,
            )
    print("ROW_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
