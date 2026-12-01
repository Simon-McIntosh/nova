"""A fixture machine is built once and read by every later launch.

The stored case is built on a hexagonal plasma mesh whose construction dominates
a launch: the mesh insertion and the coupling assembly take hours at production
resolution, against seconds to restore the arrays from the user-data store.  A
second launch at the same revision must therefore read the first launch's
machine rather than pay that build again, and it must never read a machine a
different description produced.
"""

import dataclasses
import os

import numpy as np

from nova.database.filepath import machine_cache_root
from nova.database.zarrstore import ZarrStore

from tests import test_equilibrium_forward_reference as owner

CELLS = -300


def _values(shape, dtype=np.float64):
    return np.arange(np.prod(shape), dtype=dtype).reshape(shape)


def _synthetic_machine() -> owner.HexMachine:
    """Return a small machine carrying every array the store round-trips."""
    return owner.HexMachine(
        coilset=None,
        source_current=_values((2,), np.float32),
        passive_columns=1,
        node=_values((3, 2)),
        area=_values((3,), np.float32),
        cell_polygons=(_values((4, 2)), _values((5, 2)), _values((6, 2))),
        hexagon=np.array([True, False, True]),
        stencil=_values((2, 3), np.int32),
        wall_node=_values((2, 2)),
        source_to_grid=_values((3, 2)),
        plasma_to_grid=_values((3, 3)),
        plasma_to_grid_r=_values((3, 3)),
        plasma_to_grid_z=_values((3, 3)),
        sampling_vertices=_values((3, 6), np.int16),
        sample_coordinates=_values((4, 2)),
        source_to_sample=_values((4, 2)),
        plasma_to_sample=_values((4, 3)),
        plasma_to_sample_r=_values((4, 3)),
        plasma_to_sample_z=_values((4, 3)),
        source_to_wall=_values((2, 2)),
        plasma_to_wall=_values((2, 3)),
        plasma_to_wall_r=_values((2, 3)),
        plasma_to_wall_z=_values((2, 3)),
        radial_field=(
            _values((3, 2)),
            _values((3, 3)),
            _values((3, 3)),
            _values((3, 3)),
        ),
        vertical_field=(
            _values((3, 2)),
            _values((3, 3)),
            _values((3, 3)),
            _values((3, 3)),
        ),
    )


class _SyntheticStore:
    """Serve one temporary store whose group follows the requested identity.

    ``NOVA_MACHINE_CACHE_READ_DISABLED=1`` applies the declared negative control:
    each launch receives a store of its own, so the second launch cannot read the
    first launch's group and pays the build again.
    """

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.identity = {}
        self.launches = 0

    def __call__(self, _case, _cells, *, passive=True):
        assert passive
        root = self.tmp_path
        if os.environ.get("NOVA_MACHINE_CACHE_READ_DISABLED") == "1":
            self.launches += 1
            root = self.tmp_path / f"launch-{self.launches}"
        store = ZarrStore(filename="fixture_machine", dirname=root)
        store.group = store.hash_attrs(self.identity)
        return store, self.identity


def test_machine_cache_store_is_shared_across_run_scoped_data_homes(
    tmp_path, monkeypatch
):
    """Two launches that scope XDG_DATA_HOME away from each other share one store."""

    def store_at(data_home):
        monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
        return ZarrStore(
            filename=owner.MACHINE_CACHE_FILENAME, dirname="machine_cache.nova"
        )

    first = store_at(tmp_path / "run-one")
    second = store_at(tmp_path / "run-two")

    assert first.filepath == second.filepath
    assert machine_cache_root() in first.filepath.parents
    assert tmp_path not in first.filepath.parents


def test_the_store_helper_ignores_run_scoped_data_homes(tmp_path, monkeypatch):
    """The helper the launch path calls opens one store whatever XDG_DATA_HOME is.

    This exercises the owner's own store constructor rather than naming the
    directory it should use, so reverting that constructor to a dirname that
    resolves through the data home fails here.
    """
    case = owner.require_reference()
    located = []
    for name in ("first-launch", "second-launch"):
        home = tmp_path / name
        home.mkdir()
        monkeypatch.setenv("XDG_DATA_HOME", str(home))
        monkeypatch.delenv("NOVA_MACHINE_CACHE_ROOT", raising=False)
        store, identity = owner._machine_cache_store(case, CELLS, passive=False)
        assert home not in store.filepath.parents, store.filepath
        assert machine_cache_root() in store.filepath.parents, store.filepath
        located.append((store.filepath, identity))

    assert located[0][0] == located[1][0], located
    assert located[0][1] == located[1][1], "the identity must not follow the data home"


def test_machine_cache_root_override_moves_the_store(tmp_path, monkeypatch):
    """A launch can pin the store at a writable root of its own."""
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("NOVA_MACHINE_CACHE_ROOT", str(tmp_path / "shared"))
    store = ZarrStore(
        filename=owner.MACHINE_CACHE_FILENAME, dirname="machine_cache.nova"
    )
    assert tmp_path.joinpath("shared") in store.filepath.parents


def test_second_launch_restores_the_published_machine(tmp_path, monkeypatch):
    """The second request reads the first request's machine instead of building."""
    source = _SyntheticStore(tmp_path)
    source.identity = {
        "schema": owner.MACHINE_CACHE_SCHEMA,
        "description": "stored-case",
    }
    builds = []

    def build(_case, _cells, *, passive=True):
        assert passive
        builds.append(True)
        return _synthetic_machine()

    monkeypatch.setattr(owner, "_machine_cache_store", source)
    monkeypatch.setattr(owner, "build_machine", build)

    cold = owner.cached_machine(None, CELLS, passive=True)
    warm = owner.cached_machine(None, CELLS, passive=True)

    assert builds == [True]
    assert not cold.cache_receipt.hit
    assert warm.cache_receipt.hit
    assert warm.cache_receipt.key == cold.cache_receipt.key
    assert "status=cold" in owner.machine_cache_summary("stored", cold)
    assert "status=warm" in owner.machine_cache_summary("stored", warm)
    owner.assert_machine_arrays_bitwise_identical(cold, warm)


def test_a_changed_machine_description_rebuilds_rather_than_reading_stale_arrays(
    tmp_path, monkeypatch
):
    """A machine whose description changed never reads the earlier build."""
    source = _SyntheticStore(tmp_path)
    source.identity = {"schema": owner.MACHINE_CACHE_SCHEMA, "description": "original"}
    builds = []

    def build(_case, _cells, *, passive=True):
        builds.append(source.identity["description"])
        return _synthetic_machine()

    monkeypatch.setattr(owner, "_machine_cache_store", source)
    monkeypatch.setattr(owner, "build_machine", build)

    first = owner.cached_machine(None, CELLS, passive=True)
    source.identity = {"schema": owner.MACHINE_CACHE_SCHEMA, "description": "changed"}
    second = owner.cached_machine(None, CELLS, passive=True)

    assert builds == ["original", "changed"]
    assert not first.cache_receipt.hit
    assert not second.cache_receipt.hit
    assert second.cache_receipt.key != first.cache_receipt.key


def test_stored_case_identity_is_stable_and_tracks_the_description():
    """One description always yields one key, and a changed one yields another."""
    case = owner.require_reference()

    reference = owner.machine_cache_identity(case, CELLS, passive=False)
    assert owner.machine_cache_identity(case, CELLS, passive=False) == reference
    assert owner.machine_cache_identity(case, -200, passive=False) != reference
    assert owner.machine_cache_identity(case, CELLS, passive=True) != reference


def test_a_changed_reference_array_moves_the_store_key():
    """Content regenerated at another revision never reads the earlier build."""
    case = owner.require_reference()

    reference = owner.machine_cache_identity(case, CELLS, passive=False)
    regenerated = np.array(case.psi_norm, copy=True)
    regenerated.flat[0] += 1.0

    assert (
        owner.machine_cache_identity(
            dataclasses.replace(case, psi_norm=regenerated), CELLS, passive=False
        )
        != reference
    )
