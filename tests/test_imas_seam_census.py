"""Contract tests for the IMAS seam census.

The census is the import-graph scan the one-seam machine record reads.
These tests hold the properties that make its coverage claim meaningful: every
censused file carries a row, the classes map to the destinations the record acts
on, the controls are populated, and the record renders the rows it counted.
"""

from __future__ import annotations

import re  # noqa: F401
from pathlib import Path

import pytest

from scripts import imas_seam_census as census_module

ROOT = Path(__file__).resolve().parents[1]
AMBIX = Path("/home/ITER/mcintos/Code/imas-ambix")

# Assembled rather than written out, so this file carries no literal reference
# to the deleted module and cannot trip the guard it tests.
MAGNETICS_MODULE = ".".join(("nova", "imas", "magnetics"))

# Written out here rather than read from the assigning map, so a wrong
# destination in the map cannot satisfy its own check.
DESTINATION_BY_CLASS = {
    "generic reader": "stays",
    "generic writer": "stays",
    "machine authoring or publication": "moves to the ingest member",
    "machine analysis": "generalised when its machine's authoring moves",
    "convention conversion": "conversion moves to the ingest member",
    "convention statement": "rewired to the literal COCOS 17 values",
    "unreached": "deleted",
}


@pytest.fixture(scope="module")
def census():
    return census_module.build_census(ROOT, AMBIX if AMBIX.is_dir() else None)


def test_every_censused_file_carries_a_row(census):
    assert census.counts["candidate_files_unrowed"] == 0
    row_paths = {row.path for row in census.rows}
    for path in sorted((ROOT / "nova" / "imas").glob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        assert rel in row_paths, rel


def test_every_machine_named_module_outside_imas_carries_a_row(census):
    row_paths = {row.path for row in census.rows}
    pattern = re.compile(r"^(mast|diiid|machine)_")
    for path in sorted((ROOT / "nova").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        if not pattern.match(path.stem):
            continue
        rel = path.relative_to(ROOT).as_posix()
        assert rel in row_paths, rel


def test_the_scan_reads_the_covered_trees(census):
    assert set(census_module.TREE_DIRECTORIES) <= set(census.trees)
    assert census.files_seen > 0


def test_the_row_count_states_the_files_it_covers(census):
    counts = census.counts
    assert counts["rows_total"] == (
        counts["module_rows"] + counts["importer_rows"] + counts["convention_rows"]
    )
    assert counts["files_with_module_rows"] == len({row.path for row in census.rows})


def test_each_destination_follows_its_class(census):
    for row in census.rows:
        assert row.cls in DESTINATION_BY_CLASS, row.cls
        assert row.destination == DESTINATION_BY_CLASS[row.cls], row.path


def test_the_classes_cover_every_row(census):
    for row in census.rows:
        assert row.cls in census_module.CLASS_GLOSSARY


def test_the_importer_rows_name_a_censused_module(census):
    censused = {row.module for row in census.rows}
    assert census.importer_rows
    for row in census.importer_rows:
        assert set(row.imports) & censused
        assert row.destination == DESTINATION_BY_CLASS[row.cls], row.path


def test_the_dataset_control_reports_known_importers(census):
    assert census.dataset_control
    modules = {site.rsplit(":", 1)[0] for site in census.dataset_control}
    assert "nova.equilibrium.inverse" in modules
    assert "nova.io.egress" in modules


def test_the_convention_control_reports_the_statement_and_the_conversions(census):
    control = dict(census.convention_control)
    assert dict(census.convention_control)["nova/equilibrium/convention.py"] == (
        "convention statement"
    )
    assert control["nova/io/ingest.py"] == "convention conversion"
    assert control["nova/io/signalstore.py"] == "convention conversion"


def test_the_convention_scan_finds_every_converters_import_of_the_algebra(census):
    paths = {row.path for row in census.convention_rows}
    assert "nova/equilibrium/convention.py" in paths
    assert "nova/io/signalstore.py" in paths


def test_duplicate_capabilities_name_both_implementations(census):
    rows = {row.path: row for row in census.rows}
    duplicate_rows = [row for row in census.rows if row.duplicates]
    assert duplicate_rows
    for row in duplicate_rows:
        for duplicate in row.duplicates:
            other = duplicate.rsplit(":", 1)[0]
            assert other in rows, (row.path, duplicate)


def test_destinations_name_the_outcome(census):
    destinations = set(DESTINATION_BY_CLASS.values())
    destinations |= {row.destination for row in census.convention_rows}
    assert destinations
    assert not [value for value in destinations if "\u00a7" in value]


def test_a_machine_row_names_the_machine_it_serves(census):
    # A row that is served by one named machine states which.  Both the MAST and
    # the DIII-D authoring have moved into the ingest member, which the census
    # scans as an import target only, so nova carries no row for either machine.
    served = sorted(set(row.machine for row in census.rows) - {"—", "any machine"})
    assert not served, served
    assert not [row for row in census.rows if row.machine in {"MAST", "DIII-D"}]
    assert [row for row in census.rows if row.machine == "any machine"]


def test_no_convention_row_stays(census):
    staying = [row.path for row in census.convention_rows if row.destination == "stays"]
    assert not staying, staying


def test_an_algebra_reader_that_states_the_internal_convention_is_rewired(census):
    rows = {row.path: row for row in census.convention_rows}
    for path in (
        "nova/equilibrium/contour_tree.py",
        "nova/equilibrium/topology.py",
        "nova/imas/extrapolate.py",
    ):
        assert rows[path].destination == census_module.CONVENTION_REWIRED, path


def test_a_converter_that_translates_dd_versions_moves(census):
    rows = {row.path: row for row in census.convention_rows}
    row = rows["tests/test_dd_translator.py"]
    assert row.destination == census_module.CONVENTION_MOVES


def test_the_deletion_guard_derives_its_modules_from_git():
    deleted = census_module.deleted_modules_since_landing()
    assert deleted
    # magnetics was deleted by a merge after the census landed and the old
    # hand-kept list never named it; deriving from history covers it.
    assert MAGNETICS_MODULE in deleted


def test_a_deleted_module_leaves_no_file_and_no_row(census):
    modules = {row.module for row in census.rows}
    for module in census_module.deleted_modules_since_landing():
        parts = module.split(".")
        assert not (ROOT / Path(*parts).with_suffix(".py")).exists(), module
        assert not (ROOT / Path(*parts) / "__init__.py").exists(), module
        assert module not in modules, module


def test_no_module_remains_classed_unreached(census):
    unreached = sorted(row.path for row in census.rows if row.cls == "unreached")
    assert unreached == []


def test_an_unreached_row_has_no_importer(census):
    reachable = {name for row in census.importer_rows for name in row.imports}
    for row in census.rows:
        if row.cls == "unreached":
            assert row.module not in reachable, row.module


def test_no_covered_tree_names_a_deleted_module():
    assert census_module.deleted_module_references(ROOT) == {}


def test_a_planted_import_of_a_deleted_module_is_named(tmp_path):
    planted = tmp_path / "nova" / "imas" / "holder.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("from nova.imas import magnetics\n", encoding="utf-8")
    found = census_module.deleted_module_references(tmp_path)
    assert MAGNETICS_MODULE in found
    assert found[MAGNETICS_MODULE] == ("nova/imas/holder.py:1",)


def test_check_deleted_exits_nonzero_on_a_planted_magnetics_import(tmp_path):
    planted = tmp_path / "nova" / "imas" / "holder.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("from nova.imas import magnetics\n", encoding="utf-8")
    status = census_module.main(
        [
            "--root",
            str(tmp_path),
            "--ambix",
            str(tmp_path / "absent"),
            "--html",
            str(tmp_path / "census.html"),
            "--check-deleted",
        ]
    )
    assert status == 1


def test_the_reference_shots_name_a_shot_per_machine(census):
    machines = {shot["machine"]: shot["shot"] for shot in census.reference_shots}
    assert machines["MAST"] == "21978"
    assert machines["DIII-D"] == "d3d_shot_00000c4a7b"


def test_the_diiid_reference_shot_renders_as_text(census):
    shots = {shot["machine"]: shot for shot in census.reference_shots}
    source = shots["DIII-D"]["source"]
    assert isinstance(source, str)
    assert "diiid-forward-onboarding" in source
    page = census_module.render_html(census)
    assert (
        "<td>docs/plans/diiid-forward-onboarding.html, "
        "representative forward frame 102</td>"
    ) in page
    assert "('docs/plans" not in page


def test_the_machine_rows_name_their_upstream_map(census):
    # The MAST authoring lives in the ingest member now, so no nova row serves
    # one named machine and binds its map.  The generic rows that name both
    # machine maps stay, and the reference shot is still recorded.
    assert not [row for row in census.rows if row.machine == "MAST" and row.ambix_map]
    for row in census.rows:
        assert all("machine_maps" in path for path in row.ambix_map)
    assert "MAST" in {shot["machine"] for shot in census.reference_shots}


@pytest.mark.skipif(not AMBIX.is_dir(), reason="imas-ambix checkout is not present")
def test_the_ambix_source_and_tests_appear_as_importers(census):
    ambix_rows = [
        row for row in census.importer_rows if row.path.startswith("imas_ambix/")
    ]
    assert ambix_rows


def test_the_record_renders_the_rows(census):
    page = census_module.render_html(census)
    assert str(census.counts["module_rows"]) in page
    assert "nova/imas/reconstruction_loop.py" in page
    assert page.startswith("<!DOCTYPE html>")


RECORD_PATH = ROOT / "docs" / "research" / "imas-seam-census.html"


def _projection_difference(committed, expected):
    lines = []

    def signature(collection, row):
        if collection == "module_rows":
            return (row["path"], row["class"], row["destination"], row["basis"])
        return (row["path"], row["class"], row["destination"])

    for collection in ("module_rows", "importer_rows", "convention_rows"):
        have = {signature(collection, row) for row in committed.get(collection, [])}
        want = {signature(collection, row) for row in expected[collection]}
        for missing in sorted(want - have):
            lines.append(
                "  missing from the record: " + collection + " " + str(missing)
            )
        for extra in sorted(have - want):
            lines.append("  only in the record: " + collection + " " + str(extra))
    for key in ("reference_shots", "counts", "dataset_control", "convention_control"):
        if committed.get(key) != expected[key]:
            lines.append(
                "  "
                + key
                + " differs: record="
                + repr(committed.get(key))
                + " | fresh="
                + repr(expected[key])
            )
    return "\n".join(lines or ["  the projections differ outside the row collections"])


def test_the_committed_record_matches_a_fresh_scan():
    fresh = census_module.record_projection(census_module.build_census(ROOT, None))
    committed = census_module.load_record_projection(RECORD_PATH)
    if committed == fresh:
        return
    pytest.fail(
        "the committed IMAS seam census record is stale: the rows this "
        "repository's trees yield now differ from the record.\n"
        + _projection_difference(committed, fresh)
        + "\n\nRegenerate the record with:\n\n  "
        + census_module.REGENERATE_COMMAND
        + "\n"
    )


def test_check_exits_under_the_covering_scan(tmp_path):
    target = tmp_path / "census.html"
    status = census_module.main(
        ["--root", str(ROOT), "--ambix", str(AMBIX), "--html", str(target)]
        if AMBIX.is_dir()
        else [
            "--root",
            str(ROOT),
            "--ambix",
            str(tmp_path / "absent"),
            "--html",
            str(target),
        ]
    )
    assert status == 0
    assert target.is_file()
