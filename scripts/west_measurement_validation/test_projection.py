"""Pin the poloidal-probe projection to the IMAS data-dictionary definition.

The data dictionary defines the recorded quantity at
``magnetics/b_field_pol_probe/field`` (DD 4.1.0) as the field along

    n = cos(poloidal_angle)*cos(toroidal_angle)*grad(R)
        - sin(poloidal_angle)*grad(Z)
        + cos(poloidal_angle)*sin(toroidal_angle)*grad(Phi)/norm(grad(Phi))

and ``magnetics/b_field_pol_probe/poloidal_angle`` as "angle of the sensor
normal vector ... with respect to horizontal plane (clockwise theta-like
angle). Zero if sensor normal vector fully in the horizontal plane and oriented
towards increasing major radius."

Every WEST poloidal probe sits at ``toroidal_angle = 0``, so the recorded
component is ``B_n = B_R cos(theta) - B_Z sin(theta)``.  The sign of the
vertical term is the whole content of this test: the opposite sign was what the
measurement harness used before the probe-gain record established the
dictionary form.
"""

import numpy as np

from scripts.west_measurement_validation import measure

DD_FIELD_DOCUMENTATION = (
    "n = cos(poloidal_angle)*cos(toroidal_angle)*grad(R) "
    "- sin(poloidal_angle)*grad(Z) "
    "+ cos(poloidal_angle)*sin(toroidal_angle)*grad(Phi)/norm(grad(Phi))"
)


def diagnostics(angles, toroidal=None):
    """Return a diagnostics record carrying probe angles and orientations."""
    toroidal = [False] * len(angles) if toroidal is None else toroidal
    return {
        "probes": [
            {"angle": angle, "toroidal": flag}
            for angle, flag in zip(angles, toroidal, strict=True)
        ]
    }


def test_the_dictionary_defines_a_minus_sign_on_the_vertical_term():
    assert "- sin(poloidal_angle)*grad(Z)" in DD_FIELD_DOCUMENTATION


def test_zero_angle_records_the_radial_component():
    field = np.array([[2.5, -7.0]])
    projected = measure.project(field, np.array([0.0]))
    np.testing.assert_allclose(projected, [2.5])


def test_right_angle_records_minus_the_vertical_component():
    field = np.array([[2.5, -7.0]])
    projected = measure.project(field, np.array([np.pi / 2]))
    np.testing.assert_allclose(projected, [7.0])


def test_general_angle_records_the_dictionary_expression():
    field = np.array([[2.5, -7.0], [0.0, 1.0], [-3.0, 4.0]])
    angles = np.array([0.3, 1.1, -2.0])
    expected = field[:, 0] * np.cos(angles) - field[:, 1] * np.sin(angles)
    np.testing.assert_allclose(measure.project(field, angles), expected)


def test_probe_angles_selects_the_poloidal_probes():
    record = diagnostics([0.1, 0.2, 0.3], toroidal=[False, True, False])
    np.testing.assert_allclose(measure.probe_angles(record), [0.1, 0.3])


def test_projection_is_linear_in_the_field():
    field = np.array([[1.0, 2.0], [-4.0, 0.5]])
    angles = np.array([0.4, 2.2])
    scaled = 3.0 * measure.project(field, angles)
    np.testing.assert_allclose(measure.project(3.0 * field, angles), scaled)


def test_the_vertical_term_changes_the_projection():
    """A sign fault on the vertical term is visible on a non-radial probe."""
    field = np.array([[0.0, 5.0]])
    angle = np.array([np.pi / 4])
    dictionary = measure.project(field, angle)
    opposite = field[:, 0] * np.cos(angle) + field[:, 1] * np.sin(angle)
    assert not np.isclose(dictionary, opposite)
