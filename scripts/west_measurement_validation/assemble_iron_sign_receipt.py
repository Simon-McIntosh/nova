"""Compose the iron-sign receipt from the runs that produced each stage.

The reproduction, the analytic sphere and the per-group solves were run as
separate jobs so that a slow mesh could not hold the others.  Each job wrote
its own receipt with the git revision and the command it ran; this step joins
them into one record, refusing any source that does not carry the stage it is
being read for, and recording every source's path and digest so a reader can
check the joined numbers against the files they came from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STAGES = ("reproduce", "analytic", "groups")


def load(path):
    with path.open() as stream:
        return json.load(stream)


def fixed_gain_arm(as_built, gained, gain):
    """Recover the fit with the air amplitude held at `gain`.

    Regressing `measured - gain * air` on `[1, iron]` only changes the response,
    so the iron coefficient is affine in the gain and its residual sum of
    squares is quadratic.  Two solved arms therefore determine the fit at any
    other gain exactly: the arm at gain one and the free-gain minimum.
    """
    gain_free = gained["gain"]
    slope_one = as_built["slope"]
    slope_free = gained["slope"]
    slope_per_gain = (slope_free - slope_one) / (gain_free - 1.0)
    slope = slope_one + slope_per_gain * (gain - 1.0)
    rms_free = gained["rms_mT"]
    rms_one = as_built["rms_mT"]
    rms = float(
        np.sqrt(
            rms_free**2
            + (rms_one**2 - rms_free**2) * ((gain - gain_free) / (1.0 - gain_free)) ** 2
        )
    )
    return dict(
        gain=float(gain),
        slope=float(slope),
        slope_error=float(as_built["slope_error"] * rms / rms_one),
        slope_per_gain=float(slope_per_gain),
        rms_mT=rms,
    )


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--sphere", type=Path, required=True)
    parser.add_argument("--groups", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    record = load(args.base)
    if "reproduce" not in record:
        raise SystemExit(f"{args.base} carries no reproduction stage")
    sources = [args.base]

    sphere = load(args.sphere)
    if "analytic" not in sphere:
        raise SystemExit(f"{args.sphere} carries no analytic stage")
    record["analytic"] = sphere["analytic"]
    sources.append(args.sphere)

    members = None
    meshes = {}
    for path in args.groups:
        source = load(path)
        if "groups" not in source:
            raise SystemExit(f"{path} carries no group stage")
        if members is None:
            members = source["groups"]["members"]
        elif source["groups"]["members"] != members:
            raise SystemExit(f"{path} selected different coil groups")
        for mesh, row in source["groups"]["meshes"].items():
            if mesh in meshes:
                raise SystemExit(f"{mesh} was solved twice")
            meshes[mesh] = row
        sources.append(path)
    record["groups"] = dict(meshes=meshes, members=members)
    superposition = {}
    for mesh, row in meshes.items():
        vectors = [np.asarray(values["projected"]) for values in row["rows"].values()]
        total = np.asarray(record["reproduce"][mesh]["projected"]["iron"])
        combined = np.sum(vectors, axis=0)
        superposition[mesh] = dict(
            correlation=float(np.corrcoef(combined, total)[0, 1]),
            norm_ratio=float(np.linalg.norm(combined) / np.linalg.norm(total)),
        )
    record["groups"]["superposition"] = superposition
    for mesh, row in meshes.items():
        calibrated = record["reproduce"][mesh]["air"]["dictionary"]["comparison"][
            "probe"
        ]["air"]["own_gain"]
        record["groups"].setdefault("calibrated_gain", {})[mesh] = dict(
            gain=float(calibrated),
            note="gain and offset the air arm alone asks for on the probes",
            groups={
                group: fixed_gain_arm(
                    values["as_built"], values["gain_fitted"], calibrated
                )
                for group, values in row["coefficients"].items()
            },
        )
    for mesh, row in meshes.items():
        air = np.asarray(record["reproduce"][mesh]["projected"]["air"])
        iron = np.asarray(record["reproduce"][mesh]["projected"]["iron"])
        record["reproduce"][mesh]["collinearity"] = dict(
            correlation=float(np.corrcoef(air, iron)[0, 1]),
            air_spread_mT=float(np.std(air) * 1e3),
            iron_spread_mT=float(np.std(iron) * 1e3),
        )
        collinearity = {}
        for group, values in row["rows"].items():
            collinearity[group] = float(
                np.corrcoef(np.asarray(values["projected"]), np.asarray(air))[0, 1]
            )
        row["correlation_with_air"] = collinearity
    record["composed_from"] = [
        dict(path=str(path), sha256=digest(path), revision=load(path).get("revision"))
        for path in sources
    ]
    record["phase"] = "complete"

    temporary = args.output.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(f"wrote {args.output}")
    for mesh in sorted(meshes):
        print(mesh, json.dumps(meshes[mesh]["coefficients"]))


if __name__ == "__main__":
    main()
