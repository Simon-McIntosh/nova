"""Guards for the coil-sign arm.

The arm scores a scratch perturbation of the as-built air-core model, so the
tests check the perturbations against quantities from outside the scoring code:
reversing a group's current sign must reverse that group's field and leave every
other group's field untouched, and applying the flip twice must restore the
as-built field bit for bit.  The second property is the declared negative
control: if only one flip is applied, the restored-field assertion fails.
"""

import numpy as np

from scripts.west_measurement_validation import coil_gap, coil_sign

# A synthetic census in two declared groups, at well-separated centres.
CENSUS = [
    dict(name="A", r=1.0, z=0.0, dr=0.6, dz=1.0, nturn=10.0),
    dict(name="Bh", r=3.0, z=0.5, dr=0.3, dz=0.6, nturn=4.0),
]
CURRENTS = {
    "A": 2.0e4,
    "Bh": -5.0e3,
    **{name: 0.0 for name in ["Bb", "Dh", "Db", "Eh", "Eb", "Fh", "Fb"]},
}
PROBES = np.array(
    [[1.2, 0.0], [2.1, 0.8], [3.4, -1.1], [4.2, 0.0], [5.0, 1.2]],
)


def filaments(currents):
    return coil_gap.build_filaments(currents, census=CENSUS)


def projected(currents, angles):
    return coil_gap.project(PROBES, angles, filaments(currents))


def test_flip_reverses_only_the_named_group():
    """Reversing one group subtracts twice that group's own field."""
    angles = np.array([0.1, 0.5, 0.0, -0.3, 0.2])
    base = projected(CURRENTS, angles)
    solenoid_only = {
        name: (CURRENTS[name] if name == "A" else 0.0) for name in CURRENTS
    }
    solenoid_field = projected(solenoid_only, angles)
    flipped = projected(
        coil_sign.flip_group_currents(CURRENTS, "central_solenoid"), angles
    )
    np.testing.assert_allclose(flipped, base - 2.0 * solenoid_field, atol=1e-18)
    # The other group's field survives, so the total is not simply negated.
    assert not np.allclose(flipped, -base, atol=0.0)


def test_double_flip_restores_the_as_built_field():
    """Two applications of one group's flip restore the as-built field exactly.

    This is the negative control: applying the flip only once changes the
    field, so a test that drops the second application fails here.
    """
    angles = np.linspace(-0.6, 0.6, PROBES.shape[0])
    base = projected(CURRENTS, angles)
    once = projected(
        coil_sign.flip_group_currents(CURRENTS, "central_solenoid"), angles
    )
    twice = projected(
        coil_sign.flip_group_currents(
            coil_sign.flip_group_currents(CURRENTS, "central_solenoid"),
            "central_solenoid",
        ),
        angles,
    )
    np.testing.assert_allclose(twice, base, rtol=0.0, atol=0.0)
    assert not np.allclose(once, base), "a single flip must change the field"


def test_near_radial_mask_uses_the_sine_threshold():
    """The near-radial subset is |sin(theta)| < 0.4, exactly."""
    angles = np.array([0.0, 0.39, -0.4, 0.42, np.pi / 2])
    mask = coil_sign.near_radial_mask(angles)
    # |sin(-0.4)| = 0.389 < 0.4, so the negative angle is inside the subset.
    assert mask.tolist() == [True, True, True, False, False]


def test_flipped_field_correlation_negates():
    """A single group reversal negates that group's contribution, not the total."""
    angles = np.linspace(-0.6, 0.6, PROBES.shape[0])
    solenoid_only = {
        name: (CURRENTS[name] if name == "A" else 0.0) for name in CURRENTS
    }
    base = projected(solenoid_only, angles)
    flipped = projected(
        coil_sign.flip_group_currents(solenoid_only, "central_solenoid"), angles
    )
    np.testing.assert_allclose(flipped, -base, rtol=1e-14, atol=1e-18)
