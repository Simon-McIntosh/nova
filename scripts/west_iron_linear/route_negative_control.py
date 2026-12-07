"""Mutate the agreement check and show the perturbed-route test goes red.

The property this node adds is that a route perturbed by ``1e-10`` fails the
``1e-11`` coefficient bar. The mutation removes that property by making the
coefficient verdict always pass. The arm must then fail on the perturbed test:
a route that changes a value would otherwise be admitted unnoticed.

The tree is extracted from the committed revision rather than taken from the
working copy, so the mutation is applied to exactly what a reader can check out
and the source file in the worktree is never modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile

from scripts.iron_graded_refinement.gate import arm, prepare

MUTATION = "coefficient_pass=bool(worst <= COEFFICIENT_BAR),"
REPLACEMENT = "coefficient_pass=True,"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tree = Path(tempfile.mkdtemp(prefix="route-agreement-mutant-"))
    archive = subprocess.run(
        ["git", "-C", str(args.source), "archive", args.revision],
        check=True,
        capture_output=True,
    )
    subprocess.run(["tar", "-x", "-C", str(tree)], input=archive.stdout, check=True)
    prepare(tree, args.revision, args.source)
    module = tree / "scripts/west_iron_linear/agreement.py"
    text = module.read_text()
    assert text.count(MUTATION) == 1, "the coefficient verdict is not where expected"
    module.write_text(text.replace(MUTATION, REPLACEMENT))
    receipt = arm(
        "route-agreement-mutant",
        tree,
        args.revision,
        [
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-s",
            "-q",
            "tests/test_magnetisation.py",
            "-k",
            "route_agreement_refuses_a_route_perturbed_by_one_e_minus_ten",
        ],
        args.output,
    )
    print("mutant tree " + str(tree), flush=True)
    assert receipt["exit"] != 0, "the mutation escaped the perturbed-route refusal"
    print("NEGATIVE-CONTROL ADMITTED: exit " + str(receipt["exit"]), flush=True)


if __name__ == "__main__":
    main()
