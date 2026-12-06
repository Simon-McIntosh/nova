"""The MAST authoring lives on one side of the seam.

nova may not import this member, no module in nova may be named for the
machine, and no consumer in this repository may be left importing a module the
move took out of nova.  Exactly one module in the tree authors the MAST
description IDSs.
"""

from __future__ import annotations

import ast
from pathlib import Path

from nova_ingest import mast_description


REPOSITORY = Path(__file__).resolve().parents[3]
CONSUMER_TREES = ("nova", "apps", "scripts", "benchmarks", "tests", "packages")
AUTHORING_TREES = ("nova", "packages", "scripts", "benchmarks")

MOVED_MODULES = (
    "nova.catalog.mast_geometry",
    "nova.imas.machine_artifact",
    "nova.imas.machine_quantities",
    "nova.imas.mast_chain_factory",
    "nova.imas.mast_fitted_parameters",
    "nova.imas.mast_geometry",
    "nova.imas.mast_solve_input_ids",
    "nova.media.sources.mast_efit",
    "nova.scripts.mast_acquisition_sweep",
    "nova.scripts.mast_calibration_experiments",
    "nova.scripts.mast_catalog_geometry",
    "nova.scripts.mast_machine_artifact",
    "nova.scripts.mast_passive_calibration",
    "nova.scripts.mast_vacuum_refinement",
    "nova.scripts.mast_winding_lattice",
)
"""The modules the move took out of nova, by the names consumers used."""


def _python_files(*roots: str):
    for root in roots:
        for path in sorted((REPOSITORY / root).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.add(node.module)
            for alias in node.names:
                imported.add(f"{node.module}.{alias.name}")
    return imported


def test_no_nova_module_is_named_for_the_machine():
    offenders = [
        str(path.relative_to(REPOSITORY))
        for path in _python_files("nova")
        if path.name.startswith("mast_")
    ]
    assert not offenders, offenders


def test_nova_never_imports_the_member():
    offenders = [
        str(path.relative_to(REPOSITORY))
        for path in _python_files("nova")
        if any(
            name == "nova_ingest" or name.startswith("nova_ingest.")
            for name in _imported_modules(path)
        )
    ]
    assert not offenders, offenders


def test_no_consumer_imports_a_name_the_move_removed():
    offenders: dict[str, list[str]] = {}
    for path in _python_files(*CONSUMER_TREES):
        names = _imported_modules(path)
        hits = sorted(
            name
            for name in names
            for moved in MOVED_MODULES
            if name == moved or name.startswith(f"{moved}.")
        )
        if hits:
            offenders[str(path.relative_to(REPOSITORY))] = hits
    assert not offenders


def _defined_functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def test_exactly_one_module_authors_the_mast_description_IDSs():
    authors = [
        str(path.relative_to(REPOSITORY))
        for path in _python_files(*AUTHORING_TREES)
        if {"author_catalog_ids", "author_provisional_ids", "author_refined_ids"}
        <= _defined_functions(path)
    ]
    assert authors == [
        "packages/nova-ingest/nova_ingest/mast_description.py"
    ], authors


def test_the_member_authors_the_description_it_claims():
    assert mast_description.__file__ is not None
    assert "packages/nova-ingest" in mast_description.__file__
    assert mast_description.DD_VERSION == "4.1.1"