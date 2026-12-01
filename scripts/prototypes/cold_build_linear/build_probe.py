"""Time the stored MAST-U pre-fit build and the calls inside each element insert.

Investigation harness: instruments the checkout named on the command line from
outside, so no source in that checkout is modified.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
CASE = sys.argv[2] if len(sys.argv) > 2 else "mastu"
CELLS = int(sys.argv[3]) if len(sys.argv) > 3 else -300
SKIP_SOLVE = os.environ.get("PROBE_SKIP_SOLVE") == "1"

sys.path.insert(0, str(REPO))

import nova.biot.plasmagrid as plasmagrid  # noqa: E402
import nova.biot.plasmawall as plasmawall  # noqa: E402
import nova.frame.framedata as framedata  # noqa: E402
import nova.frame.framelink as framelink  # noqa: E402
import nova.frame.multipoint as multipoint  # noqa: E402
import nova.frame.poloidalgrid as poloidalgrid  # noqa: E402


class StopProbe(Exception):
    """Raised by the solve stub when the arm measures the build only."""


STEPS: dict[str, float] = {}
CALLS: dict[str, int] = {}


def record(name: str, seconds: float) -> None:
    STEPS[name] = STEPS.get(name, 0.0) + seconds
    CALLS[name] = CALLS.get(name, 0) + 1


def snapshot() -> dict[str, float]:
    return dict(STEPS)


def instrument(cls, attribute: str, label: str) -> None:
    original = getattr(cls, attribute)

    def probe(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            record(label, time.perf_counter() - started)

    setattr(cls, attribute, probe)


instrument(poloidalgrid.PoloidalGrid, "insert", "grid.insert")
instrument(poloidalgrid.PoloidalGrid, "subframe_insert", "grid.subframe_insert")
instrument(poloidalgrid.PoloidalGrid, "linkframe", "grid.linkframe")
instrument(poloidalgrid.PoloidalGrid, "linksubframe", "grid.linksubframe")
instrument(poloidalgrid.PoloidalGrid, "update_loc_indexer", "grid.update_loc_indexer")
instrument(framedata.FrameData, "row_records", "grid.row_records")
instrument(framelink.FrameLink, "assemble", "frame.assemble")
instrument(framelink.FrameLink, "concatenate", "frame.concatenate")
instrument(multipoint.MultiPoint, "initialize", "multipoint.initialize")
instrument(multipoint.MultiPoint, "sort_link", "multipoint.sort_link")
instrument(multipoint.MultiPoint, "build", "multipoint.build")
instrument(framelink.FrameLink, "__init__", "frame.init")
instrument(plasmagrid.PlasmaGrid, "solve", "plasmagrid.solve")
instrument(plasmawall.PlasmaWall, "solve", "plasmawall.solve")

if SKIP_SOLVE:

    def _stop(self, *args, **kwargs):
        raise StopProbe()

    plasmagrid.PlasmaGrid.solve = _stop
    plasmawall.PlasmaWall.solve = _stop

from tests import test_equilibrium_forward_reference as owner  # noqa: E402
from tests import test_magnetics_fit_efit_comparison as study  # noqa: E402

print(
    f"PROBE repo={REPO} case={CASE} cells={CELLS} skip_solve={SKIP_SOLVE} "
    f"module={owner.__file__}",
    flush=True,
)

_original_insert = framelink.FrameLink.insert
INSERT_WALL = [0.0]
INSERT_COUNT = [0]
TRACE: list[tuple[int, float, float]] = []


def insert_probe(self, *args, **kwargs):
    rows_before = len(self)
    before = snapshot()
    started = time.perf_counter()
    try:
        return _original_insert(self, *args, **kwargs)
    finally:
        elapsed = time.perf_counter() - started
        INSERT_WALL[0] += elapsed
        INSERT_COUNT[0] += 1
        if rows_before >= 100:
            after = snapshot()
            deltas = {
                key: after[key] - before.get(key, 0.0)
                for key in after
                if after[key] - before.get(key, 0.0) > 0.0005
            }
            trail = " ".join(f"{key}={value:.4f}" for key, value in deltas.items())
            print(
                f"INSERT n={INSERT_COUNT[0]} rows_before={rows_before} "
                f"rows_after={len(self)} s={elapsed:.6f} wall={INSERT_WALL[0]:.3f} "
                f"| {trail}",
                flush=True,
            )
            TRACE.append((rows_before, elapsed, INSERT_WALL[0]))


framelink.FrameLink.insert = insert_probe

read_started = time.perf_counter()
data = study._read_case(CASE)
print(f"PHASE read_case s={time.perf_counter() - read_started:.3f}", flush=True)

case = data["case"]
build_started = time.perf_counter()
try:
    machine = owner.cached_machine(case, CELLS, passive=bool(case.passive))
except StopProbe:
    print(f"PROBE_SOLVE_SKIPPED s={time.perf_counter() - build_started:.3f}")
else:
    print(
        f"BUILD_MACHINE_END s={time.perf_counter() - build_started:.3f} "
        f"receipt={machine.cache_receipt}",
        flush=True,
    )

print("PROBE_STEP_SUMMARY", flush=True)
for name in sorted(STEPS):
    print(f"STEP {name} calls={CALLS[name]} total_s={STEPS[name]:.3f}", flush=True)
print(f"INSERT_TOTAL calls={INSERT_COUNT[0]} s={INSERT_WALL[0]:.3f}")

if len(TRACE) > 4:
    import math

    def fit(points):
        xs = [math.log(point[0]) for point in points]
        ys = [math.log(point[1]) for point in points]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        denom = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
        return slope

    per_call = fit(TRACE)
    cumulative = fit([(rows, wall) for rows, _, wall in TRACE])
    print(
        f"FIT calls={len(TRACE)} per_call_exponent={per_call:.3f} "
        f"cumulative_exponent={cumulative:.3f}"
    )
print("PROBE_DONE")
