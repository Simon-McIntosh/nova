"""The DIII-D authoring lives on one side of the seam.

nova may not import this member, and no module in nova may name DIII-D as its
owner. Exactly one module in the tree authors the DIII-D description IDSs, and
no consumer is left importing a name the move removed from nova.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


REPOSITORY = Path(__file__).resolve().parents[3]
CONSUMER_TREES = ("nova", "apps", "scripts", "benchmarks", "tests")
MOVED_MODULES = (
    "nova.imas.diiid_description",
    "nova.imas.diiid_machine_ids",
    "nova.imas.diiid_passive",
    "nova.imas.diiid_current",
    "nova.scripts.diiid_machine_artifact",
    "nova.media.sources.diiid_efit",
)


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


def test_no_nova_module_is_named_for_diiid():
    offenders = [
        str(path.relative_to(REPOSITORY))
        for path in (REPOSITORY / "nova").rglob("diiid_*.py")
        if "__pycache__" not in path.parts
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


def _defines(path: Path, name: str) -> bool:
    tree = ast.parse(path.read_text(), filename=str(path))
    return any(
        isinstance(node, ast.FunctionDef) and node.name == name
        for node in ast.walk(tree)
    )


def test_exactly_one_module_authors_the_diiid_description_IDSs():
    authors = [
        str(path.relative_to(REPOSITORY))
        for path in _python_files("nova", "packages", "scripts", "benchmarks")
        if _defines(path, "build_diiid_machine_ids")
    ]
    assert authors == ["packages/nova-ingest/nova_ingest/diiid_machine_ids.py"], authors


def test_the_member_authors_the_description_it_claims():
    from nova_ingest import diiid_machine_ids

    assert diiid_machine_ids.__file__ is not None
    assert "packages/nova-ingest" in diiid_machine_ids.__file__