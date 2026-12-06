"""Pin the flux-loop coil flux against an independent closed form and an integral.

The per-loop coil flux is what the loop predicts from the measured coil
currents.  It has to be right before any iron or plasma term is compared against
it.  Two independent routes check it at the vacuum slice's loop 0:

* a closed-form circular-filament flux, re-derived here from the complete
  elliptic integrals rather than called from :mod:`nova.biot.greens`;
* a numerical flux through the loop's own disk, integrating ``B_Z`` from the
  separate ``greens_bz_br`` kernel, ``psi(R, Z) = int_0^R 2 pi r B_Z(r, Z) dr``.

A third test shows the pin can fail: a one-millimetre offset of the loop radius
moves the flux by far more than the 1e-6 tolerance, so a wrong loop position is
caught rather than averaging out.
"""

from __future__ import annotations

import numpy as np
import scipy.special

from nova.biot.greens import greens_bz_br
from scripts.west_measurement_validation import inputs

TOLERANCE = 1e-6


def closed_form_filament_flux(radius, height, current, target_r, target_z):
    """Total poloidal flux [Wb] of one circular filament at a target point."""
    mu0 = 4e-7 * np.pi
    span = (radius + target_r) ** 2 + (target_z - height) ** 2
    k2 = 4.0 * radius * target_r / span
    complete_k = scipy.special.ellipkm1(1.0 - k2)
    complete_e = scipy.special.ellipe(k2)
    return (
        current
        * 2.0
        * mu0
        / np.sqrt(k2)
        * np.sqrt(radius * target_r)
        * ((1.0 - k2 / 2.0) * complete_k - complete_e)
    )


def closed_form_coil_flux(filaments, target_r, target_z):
    radius, height, amps = filaments[:3]
    return sum(
        closed_form_filament_flux(a, b, current, target_r, target_z)
        for a, b, current in zip(radius, height, amps)
    )


def disk_flux(filament, target_r, target_z, count=20001, chunk=2001):
    """Flux through the loop's disk, integrating B_Z from the field kernel."""
    radius, height, current = filament
    radial = np.linspace(0.0, target_r, count)
    integrand = np.empty(count)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        sub = radial[start:stop]
        bz, _ = greens_bz_br(
            sub[None, :],
            np.full_like(sub, target_z)[None, :],
            np.array([radius])[:, None],
            np.array([height])[:, None],
        )
        integrand[start:stop] = current * bz[0]
    return float(np.trapezoid(integrand * 2.0 * np.pi * radial, radial))


def vacuum_loop():
    diagnostic = inputs.diagnostics()
    filament = inputs.filaments(diagnostic["time_s"])
    loop = diagnostic["loops"][0]
    return diagnostic, filament, loop


def test_coil_flux_matches_independent_closed_form():
    diagnostic, filament, loop = vacuum_loop()
    point = np.array([[loop["radius"], loop["height"]]])
    built = inputs.flux(point, filament)[0]
    reference = closed_form_coil_flux(filament, loop["radius"], loop["height"])
    assert abs(built - reference) / abs(reference) < TOLERANCE


def test_coil_flux_matches_disk_integral():
    diagnostic, filament, loop = vacuum_loop()
    point = np.array([[loop["radius"], loop["height"]]])
    single = (
        filament[0][0:1],
        filament[1][0:1],
        filament[2][0:1],
        None,
    )
    built = inputs.flux(point, single)[0]
    reference = disk_flux(
        (filament[0][0], filament[1][0], filament[2][0]),
        loop["radius"],
        loop["height"],
    )
    assert abs(built - reference) / abs(reference) < TOLERANCE


def test_coil_flux_is_sensitive_to_one_millimetre():
    diagnostic, filament, loop = vacuum_loop()
    at_loop = inputs.flux(np.array([[loop["radius"], loop["height"]]]), filament)[0]
    shifted = inputs.flux(
        np.array([[loop["radius"] + 0.001, loop["height"]]]), filament
    )[0]
    assert abs(shifted - at_loop) / abs(at_loop) > TOLERANCE
