"""Operator-grid radial and vertical field blocks and their build counter.

The production operator carries a flux response matrix and, alongside it, the
radial and vertical conductor blocks that image a prescribed current onto the
operator grid. Both come from one pass of the traced Biot kernel, are cached
under the same identity, and are contracted at evaluation time. These tests
hold that contract: one kernel pass produces both, a reuse evaluates nothing,
a changed geometry evaluates again, and the counter is the instrument that
says which happened.
"""

from __future__ import annotations

import numpy as np
import pytest

from nova.biot.tiledassembly import section_component_block, section_flux_block
from nova.equilibrium.forward_operator import (
    KernelEvaluations,
    PrescribedCurrentField,
    build_prescribed_field_responses,
)
from nova.jax.config import configure_dtypes


@pytest.fixture(autouse=True)
def _double_precision():
    """Resolve working precision before any array is built."""
    configure_dtypes()
    import jax

    assert jax.config.jax_enable_x64 is True


def _sections() -> list[np.ndarray]:
    """Return three small current-carrying rectangles in the poloidal plane."""
    sections = []
    for centre_r, half_r, centre_z, half_z in (
        (1.05, 0.02, 0.00, 0.06),
        (1.20, 0.02, -0.10, 0.05),
        (0.85, 0.02, 0.12, 0.04),
    ):
        section = np.asarray(
            [
                [centre_r - half_r, centre_z - half_z],
                [centre_r + half_r, centre_z - half_z],
                [centre_r + half_r, centre_z + half_z],
                [centre_r - half_r, centre_z + half_z],
            ],
            dtype=np.float64,
        )
        sections.append(section)
    return sections


def _targets() -> np.ndarray:
    """Return the operator grid the blocks are built on."""
    radial, vertical = np.meshgrid(
        np.linspace(0.80, 1.30, 6), np.linspace(-0.30, 0.30, 5)
    )
    return np.column_stack((radial.reshape(-1), vertical.reshape(-1)))


def _build(cache=None, counter=None):
    """Build the blocks for the fixed test geometry."""
    return build_prescribed_field_responses(
        _targets(),
        _sections(),
        [0, 1, 1],
        [2.0, 1.0, 3.0],
        cache=cache,
        counter=counter,
    )


def _contract(blocks, circuit_of_section, weight, circuit_count):
    """Accumulate per-section blocks into per-circuit columns."""
    radial = np.zeros((blocks["Br"].shape[0], circuit_count))
    vertical = np.zeros((blocks["Bz"].shape[0], circuit_count))
    for index, column in enumerate(circuit_of_section):
        radial[:, column] += weight[index] * blocks["Br"][:, index]
        vertical[:, column] += weight[index] * blocks["Bz"][:, index]
    return radial, vertical


def test_one_kernel_pass_produces_both_field_blocks() -> None:
    """The blocks are the same launch's Br and Bz, not a second kernel."""
    blocks, _evaluations = section_component_block(
        _targets()[:, 0], _targets()[:, 1], _sections(), components=("Psi", "Br", "Bz")
    )
    radial, vertical = _build()
    expected_radial, expected_vertical = _contract(
        blocks, [0, 1, 1], [2.0, 1.0, 3.0], 2
    )
    np.testing.assert_array_equal(radial, expected_radial)
    np.testing.assert_array_equal(vertical, expected_vertical)
    assert radial.shape == (_targets().shape[0], 2)


def test_flux_block_is_the_psi_column() -> None:
    """The flux helper reads the same launch's Psi component."""
    blocks, _evaluations = section_component_block(
        _targets()[:, 0], _targets()[:, 1], _sections(), components=("Psi", "Br", "Bz")
    )
    flux = section_flux_block(_targets()[:, 0], _targets()[:, 1], _sections())
    np.testing.assert_array_equal(flux, blocks["Psi"])


def test_reuse_evaluates_no_kernel() -> None:
    """A second build over identical inputs records no kernel launch."""
    cache: dict = {}
    counter = KernelEvaluations()
    first = _build(cache=cache, counter=counter)
    built_count = counter.count
    assert built_count > 0
    second = _build(cache=cache, counter=counter)
    assert counter.count == built_count
    np.testing.assert_array_equal(second[0], first[0])
    np.testing.assert_array_equal(second[1], first[1])


def test_changed_geometry_evaluates_again() -> None:
    """A changed grid defeats reuse and records more kernel launches."""
    cache: dict = {}
    counter = KernelEvaluations()
    _build(cache=cache, counter=counter)
    built_count = counter.count
    moved = _targets() * np.asarray([1.01, 1.00])
    build_prescribed_field_responses(
        moved, _sections(), [0, 1, 1], [2.0, 1.0, 3.0], cache=cache, counter=counter
    )
    assert counter.count > built_count


def test_second_solve_evaluates_no_kernel() -> None:
    """A second solve reuses the blocks and records no kernel launch."""
    cache: dict = {}
    counter = KernelEvaluations()
    radial, vertical = _build(cache=cache, counter=counter)
    built_count = counter.count
    assert built_count > 0
    circuit_count = radial.shape[1]
    first_policy = PrescribedCurrentField(
        response=np.zeros((radial.shape[0], circuit_count)),
        current=np.asarray([1.5, -0.5]),
        radial_response=radial,
        vertical_response=vertical,
    )
    first = first_policy.poloidal_field()

    second_radial, second_vertical = _build(cache=cache, counter=counter)
    assert counter.count == built_count
    second_policy = PrescribedCurrentField(
        response=np.zeros((radial.shape[0], circuit_count)),
        current=np.asarray([1.5, -0.5]),
        radial_response=second_radial,
        vertical_response=second_vertical,
    )
    second = second_policy.poloidal_field()
    assert counter.count == built_count
    np.testing.assert_array_equal(np.asarray(second.radial), np.asarray(first.radial))
    np.testing.assert_array_equal(
        np.asarray(second.vertical), np.asarray(first.vertical)
    )
    np.testing.assert_array_equal(
        np.asarray(first.radial), radial @ first_policy.current
    )


def test_field_blocks_round_trip_through_the_carrier_store(tmp_path) -> None:
    """The blocks publish beside a carrier and read back under its identity."""
    from benchmarks.mast_response_carrier_warm import (
        field_block_path,
        load_field_blocks,
        write_field_blocks,
    )

    carrier = tmp_path / "semantic-identity.npz"
    carrier.write_bytes(b"")
    radial, vertical = _build()
    path = write_field_blocks(carrier, radial, vertical)
    assert path == field_block_path(carrier)
    assert path.exists()
    read_radial, read_vertical, metadata = load_field_blocks(
        carrier, response_shape=radial.shape, circuit_count=radial.shape[1]
    )
    np.testing.assert_array_equal(read_radial, radial)
    np.testing.assert_array_equal(read_vertical, vertical)
    assert metadata["shape"] == radial.shape


@pytest.mark.timeout(900)
@pytest.mark.slow
def test_persisted_cache_reads_blocks_from_a_temporary_carrier_root(tmp_path) -> None:
    """The production loader survives a carrier without blocks and reads them back.

    A pinned carrier published before the blocks existed carries no companion.
    The loader must return the flux response with the blocks absent rather than
    raise, and must carry the carrier path so a miss can be rebuilt and
    published beside that carrier; the next load through the same path must
    then read the companion. This runs on a carrier copied to a temporary root
    so the store itself is untouched.
    """
    import json
    import shutil

    from benchmarks import mast_response_carrier_warm as response_carrier
    from benchmarks.label_seed_residual_field import _persisted_response_cache

    carrier = response_carrier.DEFAULT_CARRIER
    if not carrier.exists():
        pytest.skip("the pinned response carrier is not present in the store")
    copied = tmp_path / carrier.name
    shutil.copyfile(carrier, copied)
    _response, warm = response_carrier.load_carrier(copied)
    receipt = {
        "carrier": {
            key: warm[key]
            for key in (
                "path",
                "semantic_response_identity",
                "resolved_target_digest",
                "response_sha256",
                "response_shape",
                "stored_circuit_count",
                "file_sha256",
                "size_bytes",
            )
        },
        "verdict": {"passes": True},
    }
    temporary_receipt = tmp_path / "carrier-rebuilt-receipt.json"
    temporary_receipt.write_text(json.dumps(receipt), encoding="utf-8")

    cache, _evidence = _persisted_response_cache(copied, temporary_receipt)
    assert cache["field_blocks"] is None
    assert cache["carrier_path"] == str(copied)
    with pytest.raises(response_carrier.MissingResponseCarrier):
        response_carrier.load_field_blocks(
            copied, response_shape=cache["response"].shape
        )

    rows, circuits = cache["response"].shape
    radial = np.full((rows, circuits), 1.5, dtype=np.float64)
    vertical = np.full((rows, circuits), -0.25, dtype=np.float64)
    response_carrier.write_field_blocks(copied, radial, vertical)
    read_radial, read_vertical, metadata = response_carrier.load_field_blocks(
        copied,
        response_shape=cache["response"].shape,
        circuit_count=circuits,
    )
    np.testing.assert_array_equal(read_radial, radial)
    np.testing.assert_array_equal(read_vertical, vertical)
    assert metadata["shape"] == radial.shape

    published_cache, _evidence = _persisted_response_cache(copied, temporary_receipt)
    assert published_cache["field_blocks"] is not None
    np.testing.assert_array_equal(published_cache["field_blocks"][0], radial)
    np.testing.assert_array_equal(published_cache["field_blocks"][1], vertical)
    print(
        "FIELD_BLOCK_PERSISTED_CACHE"
        f" rows={rows} circuits={circuits}"
        f" loaded={published_cache['field_blocks'][0].shape}"
    )


@pytest.mark.timeout(1800)
@pytest.mark.slow
def test_production_row_carries_field_blocks_through_two_solves(tmp_path) -> None:
    """A MAST bank row builds the blocks once and reuses them on the second solve."""
    from benchmarks.efit_forward_parity_slice import (
        DECOMPOSITION_BANK,
        _mast_case_from_selection,
        _passive_inclusive_case,
        select_slices_by_shot,
    )
    from nova.imas.mast_solve_inputs import SHOT_STORE
    from nova.jax.config import configure_dtypes

    configure_dtypes()
    row, qualification = select_slices_by_shot(DECOMPOSITION_BANK)[0]
    case, context = _mast_case_from_selection(
        SHOT_STORE, row, qualification, grid_points=41
    )
    counter = KernelEvaluations()
    _case, profile, policy = _passive_inclusive_case(
        case, context, None, field_counter=counter
    )
    built_count = counter.count
    assert built_count > 0
    assert policy["field_block_source"] == "cold build through the traced Biot owner"
    assert policy["field_block_kernel_evaluations"] > 0
    assert policy["field_block_kernel_evaluations_this_shot"] == built_count
    assert policy["field_block_shape"][1] == 101
    print(
        "FIELD_BLOCK_BUILD"
        f" rows={policy['field_block_shape'][0]}"
        f" kernel_evaluations={policy['field_block_kernel_evaluations']}"
        f" this_shot={policy['field_block_kernel_evaluations_this_shot']}"
        f" shape={policy['field_block_shape']}"
        f" counter={counter.count}"
    )
    prescribed = profile.operator.prescribed_current_field
    assert prescribed.has_field_response
    first = prescribed.poloidal_field()

    cache = {
        "response": np.asarray(prescribed.response),
        "field_blocks": (
            np.asarray(prescribed.radial_response),
            np.asarray(prescribed.vertical_response),
        ),
        "input_digests": policy["response_input_digests"],
        "audit": {
            "stored_circuit_count": policy["stored_circuit_count"],
            "section_kernel_evaluations": policy["section_kernel_evaluations"],
            "field_block_kernel_evaluations": policy["field_block_kernel_evaluations"],
            "passive_registry_minimum_overlap_fraction": policy[
                "passive_registry_minimum_overlap_fraction"
            ],
            "passive_registry_maximum_separation_m": policy[
                "passive_registry_maximum_separation_m"
            ],
        },
    }
    _case, second_profile, second_policy = _passive_inclusive_case(case, context, cache)
    assert second_policy["field_block_source"] == "persisted response carrier"
    assert second_policy["field_block_kernel_evaluations_this_shot"] == 0
    assert counter.count == built_count
    print(
        "FIELD_BLOCK_SECOND_SOLVE"
        f" this_shot={second_policy['field_block_kernel_evaluations_this_shot']}"
        f" source={second_policy['field_block_source']}"
        f" counter={counter.count}"
    )
    second = second_profile.operator.prescribed_current_field.poloidal_field()
    np.testing.assert_array_equal(np.asarray(second.radial), np.asarray(first.radial))

    carrier = tmp_path / "grid-41-carrier.npz"
    carrier.write_bytes(b"")
    cold_cache = {
        "response": cache["response"],
        "input_digests": cache["input_digests"],
        "audit": dict(cache["audit"]),
        "carrier_path": str(carrier),
    }
    rebuild_counter = KernelEvaluations()
    _case, rebuilt_profile, rebuilt_policy = _passive_inclusive_case(
        case, context, cold_cache, field_counter=rebuild_counter
    )
    assert (
        rebuilt_policy["field_block_source"]
        == "rebuilt on a cache miss through the traced Biot owner"
    )
    rebuilt_count = rebuilt_policy["field_block_kernel_evaluations_this_shot"]
    assert rebuilt_count > 0
    assert rebuild_counter.count == rebuilt_count
    assert rebuilt_policy["field_block_published_this_shot"] is True
    assert (tmp_path / "grid-41-carrier.field-blocks.npz").exists()
    print(
        "FIELD_BLOCK_CACHE_MISS"
        f" rows={rebuilt_policy['field_block_shape'][0]}"
        f" kernel_evaluations={rebuilt_count}"
        f" published={rebuilt_policy['field_block_published_this_shot']}"
    )

    hit_cache = {
        "response": cache["response"],
        "input_digests": cache["input_digests"],
        "audit": dict(cache["audit"]),
        "carrier_path": str(carrier),
    }
    hit_counter = KernelEvaluations()
    _case, hit_profile, hit_policy = _passive_inclusive_case(
        case, context, hit_cache, field_counter=hit_counter
    )
    assert (
        hit_policy["field_block_source"]
        == "persisted companion beside the response carrier"
    )
    assert hit_policy["field_block_kernel_evaluations_this_shot"] == 0
    assert hit_counter.count == 0
    hit = hit_profile.operator.prescribed_current_field.poloidal_field()
    np.testing.assert_array_equal(np.asarray(hit.radial), np.asarray(first.radial))
    print(
        "FIELD_BLOCK_CACHE_HIT"
        f" this_shot={hit_policy['field_block_kernel_evaluations_this_shot']}"
        f" source={hit_policy['field_block_source']}"
        f" counter={hit_counter.count}"
    )
