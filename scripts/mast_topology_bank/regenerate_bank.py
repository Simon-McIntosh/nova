"""Regenerate the twelve-arm MAST topology bank at the current revision.

The corroboration driver writes its receipt, figure and operand cache beside
its own module.  This launcher redirects those three paths to a caller-named
directory so a rescore at a later revision lands its own bank instead of
overwriting the committed one, and prints the summary the scorer consumes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def _load_driver(path: Path):
    spec = importlib.util.spec_from_file_location("efit_topology_corroboration", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the bank driver from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="operand cache path; defaults inside the output directory",
    )
    arguments = parser.parse_args()

    output_dir = arguments.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    driver = _load_driver(arguments.driver.resolve())
    driver.OUTPUT_JSON = output_dir / "mast-topology-bank.json"
    driver.OUTPUT_PNG = output_dir / "mast-topology-bank.png"
    cache_path = (
        arguments.cache_path.resolve()
        if arguments.cache_path is not None
        else output_dir / "mast-topology-bank-cache.npz"
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    driver.CACHE_PATH = cache_path

    payload = driver.run()
    print(
        json.dumps(
            {
                "output_json": str(driver.OUTPUT_JSON),
                "output_png": str(driver.OUTPUT_PNG),
                "cache": str(driver.CACHE_PATH),
                "summary": payload["summary"],
                "label_comparison": payload["label_comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
