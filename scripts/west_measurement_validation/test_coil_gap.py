"""Guards for the shared coil-side candidate arm and its doubling control.

Every candidate is a geometric or scale perturbation of the as-built air-core
model, so the tests check the perturbations themselves against quantities that
do not come from the same code: the as-built filament set must reproduce
``inputs.filaments_from`` exactly, the 5/6 and 6/6 extents must span the
fractions their names state, and the doubled-turns control must move the fitted
group gain by the predicted factor 1/2.  The last is the declared negative
control: leaving the turns unchanged returns a ratio of 1, so a test that
expects 1/2 fails if the doubling is ever removed.
"""

import ast
import importlib
import inspect
import json
import math

import numpy as np
import pytest

from scripts.west_measurement_validation import (
    coil_gap,
    inputs,
    plot_coil_gap,
    sign_audit,
)


def synthetic_census():
    """Return two coils in two groups, at well-separated centres."""
    return [
        dict(name="A", r=1.0, z=0.0, dr=0.6, dz=1.2, nturn=10.0),
        dict(name="Bh", r=3.0, z=0.5, dr=0.3, dz=0.6, nturn=4.0),
    ]


def single_coil():
    """Return only the central-solenoid coil, for extent and scale checks."""
    return [synthetic_census()[0]]


def test_as_built_filaments_reproduce_the_production_quadrature():
    """The as-built arm must be the production filament set, not a lookalike."""
    currents = {coil["name"]: 1.0 for coil in inputs.coil_census()}
    built = coil_gap.build_filaments(currents)
    reference = inputs.filaments_from(currents)[:3]
    for mine, theirs in zip(built, reference, strict=True):
        np.testing.assert_allclose(mine, theirs, rtol=0.0, atol=0.0)


def test_extent_five_sixths_spans_five_sixths_of_the_declared_width():
    census = single_coil()
    radius, _, _ = coil_gap.build_filaments({"A": 1.0, "Bh": 0.0}, census=census)
    span = radius.max() - radius.min()
    np.testing.assert_allclose(span, 0.6 * 5.0 / 6.0, atol=1e-12)


def test_extent_full_spans_the_whole_declared_width():
    census = single_coil()
    radius, _, _ = coil_gap.build_filaments(
        {"A": 1.0, "Bh": 0.0}, extent="full", census=census
    )
    span = radius.max() - radius.min()
    np.testing.assert_allclose(span, 0.6, atol=1e-12)


def test_the_two_extents_differ_by_one_sixth_of_the_width():
    census = single_coil()
    as_built, _, _ = coil_gap.build_filaments({"A": 1.0, "Bh": 0.0}, census=census)
    full, _, _ = coil_gap.build_filaments(
        {"A": 1.0, "Bh": 0.0}, extent="full", census=census
    )
    ratio = (as_built.max() - as_built.min()) / (full.max() - full.min())
    np.testing.assert_allclose(ratio, 5.0 / 6.0, rtol=1e-12)


def test_the_two_current_arms_differ_by_the_coil_turns():
    census = synthetic_census()
    currents = {"A": 2.0, "Bh": 0.0}
    per_turn = coil_gap.build_filaments(currents, census=census)
    ampere_turns = coil_gap.build_filaments(
        currents, current_arm="ampere_turns", census=census
    )
    np.testing.assert_allclose(per_turn[0], ampere_turns[0])
    np.testing.assert_allclose(per_turn[1], ampere_turns[1])
    np.testing.assert_allclose(per_turn[2], 10.0 * ampere_turns[2])


def test_a_group_offset_moves_only_that_group():
    census = synthetic_census()
    currents = {"A": 1.0, "Bh": 1.0}
    radius, height, _ = coil_gap.build_filaments(
        currents,
        group_offset={"central_solenoid": (0.02, 0.0)},
        census=census,
    )
    solenoid = np.arange(radius.size) < 36
    np.testing.assert_allclose(radius[solenoid].mean() - 1.0, 0.02, atol=1e-12)
    np.testing.assert_allclose(height[solenoid].mean(), 0.0, atol=1e-12)
    other = ~solenoid
    np.testing.assert_allclose(radius[other].mean(), 3.0, atol=1e-12)


def test_a_group_size_scale_scales_about_the_element_centre():
    census = single_coil()
    radius, _, _ = coil_gap.build_filaments(
        {"A": 1.0, "Bh": 0.0},
        group_scale={"central_solenoid": 1.2},
        census=census,
    )
    span = radius.max() - radius.min()
    np.testing.assert_allclose(span, 0.6 * 5.0 / 6.0 * 1.2, atol=1e-12)
    np.testing.assert_allclose((radius.max() + radius.min()) / 2, 1.0, atol=1e-12)


def test_affine_score_recovers_a_planted_offset_and_gain():
    generator = np.random.default_rng(11)
    prediction = generator.normal(size=55)
    measured = 4e-3 + 0.37 * prediction
    row = coil_gap.affine_score(prediction, measured)
    np.testing.assert_allclose(row["offset_T"], 4e-3, rtol=1e-9)
    np.testing.assert_allclose(row["gain"], 0.37, rtol=1e-9)
    assert row["calibrated_rms_mT"] == pytest.approx(0.0, abs=1e-9)


def test_curvature_fit_recovers_a_planted_vertex():
    values = np.array([value / 1000.0 for value in range(-20, 21, 2)])
    rms = 2e-3 + 1e-3 * (values - 0.004) ** 2
    fit = coil_gap.curvature_fit(values, rms)
    assert abs(fit["best"] - 0.004) < 1e-6
    assert fit["sigma"] is not None and fit["sigma"] > 0.0
    assert fit["inside"]


def test_group_gain_recovers_planted_coefficients():
    generator = np.random.default_rng(3)
    group = generator.normal(size=55)
    rest = generator.normal(size=55)
    measured = 1e-3 + 0.4 * group + 0.15 * rest
    row = coil_gap.group_gain(measured, group, rest)
    np.testing.assert_allclose(row["gain"], 0.4, rtol=1e-9)
    np.testing.assert_allclose(row["slope"], 0.15, rtol=1e-9)


def test_doubling_the_turns_halves_the_fitted_group_gain():
    """The declared control: the fitted gain moves by the predicted factor.

    The measured vector is built from the as-built group and rest fields, so
    the unchanged-turns arm returns the planted gain.  The test asserts the
    doubled arm gives 1/2 and that the unchanged arm does not, so leaving the
    turns unchanged fails the control rather than passing it.
    """
    census = synthetic_census()
    points = np.array([[1.1, 0.2], [1.4, 0.1], [1.5, 0.6], [1.3, -0.3]])
    angles = np.array([0.0, 0.5, 1.0, -0.7])
    solenoid_currents = {"A": 3.0, "Bh": 0.0}
    rest_currents = {"A": 0.0, "Bh": 2.0}
    solenoid = coil_gap.project(
        points,
        angles,
        coil_gap.build_filaments(solenoid_currents, census=census),
    )
    rest = coil_gap.project(
        points, angles, coil_gap.build_filaments(rest_currents, census=census)
    )
    measured = 2e-3 + 0.35 * solenoid + 0.05 * rest
    unchanged = coil_gap.group_gain(measured, solenoid, rest)
    doubled_field = coil_gap.project(
        points,
        angles,
        coil_gap.build_filaments(
            solenoid_currents,
            turn_scale={"central_solenoid": 2.0},
            census=census,
        ),
    )
    doubled = coil_gap.group_gain(measured, doubled_field, rest)
    np.testing.assert_allclose(unchanged["gain"], 0.35, rtol=1e-9)
    assert not math.isclose(doubled["gain"], unchanged["gain"], rel_tol=1e-6)
    np.testing.assert_allclose(doubled["gain"], 0.175, rtol=1e-9)
    np.testing.assert_allclose(doubled["gain"] / unchanged["gain"], 0.5, rtol=1e-9)


def test_wall_fit_recovers_a_planted_gain_and_wall_current():
    generator = np.random.default_rng(7)
    prediction = generator.normal(size=55)
    basis = generator.normal(size=55)
    measured = 2e-3 + 0.4 * prediction + 3e-7 * basis
    row = coil_gap.wall_fit(measured, prediction, basis)
    np.testing.assert_allclose(row["gain"], 0.4, rtol=1e-9)
    np.testing.assert_allclose(row["current_A"], 3e-7, rtol=1e-9)
    assert row["residual_rms_mT"] == pytest.approx(0.0, abs=1e-9)


def test_criteria_flags_require_both_conditions():
    reference = {"calibrated_rms_mT": 20.0}
    passing = coil_gap.criteria_flags(
        {"gain": 1.1, "calibrated_rms_mT": 10.0}, reference
    )
    assert passing["meets_both"]
    bad_gain = coil_gap.criteria_flags(
        {"gain": 1.2, "calibrated_rms_mT": 9.9}, reference
    )
    assert not bad_gain["meets_both"] and bad_gain["calibrated_at_most_half_as_built"]
    bad_rms = coil_gap.criteria_flags(
        {"gain": 1.0, "calibrated_rms_mT": 10.1}, reference
    )
    assert not bad_rms["meets_both"] and bad_rms["gain_within_0_15_of_one"]


def test_every_census_coil_belongs_to_exactly_one_group():
    members = [name for names in coil_gap.GROUPS.values() for name in names]
    assert len(members) == len(set(members))
    assert set(members) == {coil["name"] for coil in inputs.coil_census()}


def test_the_declared_groups_name_the_census_coils():
    assert coil_gap.GROUPS["central_solenoid"] == ["A"]
    assert len(coil_gap.GROUPS["divertor"]) == 8
    assert set(coil_gap.GROUPS["other_pf"]) == {
        "Bh",
        "Bb",
        "Dh",
        "Db",
        "Eh",
        "Eb",
        "Fh",
        "Fb",
    }


def test_the_slices_carry_their_pinned_hashes_and_times():
    assert coil_gap.SLICES["A"]["magnetics_sha256_prefix"] == "f65107c2be6d7029"
    assert coil_gap.SLICES["B"]["magnetics_sha256_prefix"] == "20fc8816dafaf735"
    assert coil_gap.SLICES["A"]["time"] == 32.000663
    assert coil_gap.SLICES["B"]["time"] == 32.098967


def test_build_filaments_delegates_to_the_filament_owner(monkeypatch):
    """The as-built quadrature is owned once; this arm forwards to it."""
    calls = {}
    original = inputs.filaments_from

    def spy(currents, **kwargs):
        calls["called"] = True
        return original(currents, **kwargs)

    monkeypatch.setattr(inputs, "filaments_from", spy)
    currents = {coil["name"]: 1.0 for coil in inputs.coil_census()}
    coil_gap.build_filaments(currents)
    assert calls.get("called"), "build_filaments did not call the filament owner"


def test_the_probe_evaluator_is_the_shared_one():
    assert coil_gap.evaluate is inputs.evaluate


def test_affine_score_uses_the_shared_affine_fit(monkeypatch):
    calls = {}
    original = sign_audit.affine_fit

    def spy(prediction, measured):
        calls["called"] = True
        return original(prediction, measured)

    monkeypatch.setattr(sign_audit, "affine_fit", spy)
    generator = np.random.default_rng(5)
    prediction = generator.normal(size=10)
    measured = 1e-3 + 0.5 * prediction
    row = coil_gap.affine_score(prediction, measured)
    assert calls.get("called"), "affine_score did not call the shared affine fit"
    np.testing.assert_allclose(row["gain"], 0.5, rtol=1e-9)


def test_no_function_body_carries_a_stranded_string_expression():
    """A bare string expression before the docstring is dead text, not a doc."""
    names = ("coil_gap", "inputs", "plot_coil_gap", "test_coil_gap")
    for name in names:
        module = importlib.import_module(f"scripts.west_measurement_validation.{name}")
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            body = node.body
            start = 0
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                start = 1
            for statement in body[start:]:
                assert not (
                    isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Constant)
                    and isinstance(statement.value.value, str)
                ), (name, getattr(node, "name", "<module>"))


def test_the_figure_refuses_an_incomplete_receipt(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps({"slices": {"A": {"candidates": {}}}}))
    with pytest.raises(ValueError):
        plot_coil_gap.load(path)
    path.write_text(json.dumps({"revision": "a65cfe51a"}))
    with pytest.raises(ValueError):
        plot_coil_gap.load(path)
