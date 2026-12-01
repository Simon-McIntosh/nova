"""Time the stored-MAST-U cold pre-fit build to its first fit pass, by phase.

Runs the fit-inside-iteration driver with the machine build, the plasma-grid
solve and the operator assembly instrumented from outside, and reports the
first fit pass against the phases that precede it. Investigation harness only:
no source in the checkout under test is modified.
"""

from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
CASES = sys.argv[2] if len(sys.argv) > 2 else "mastu"
OUT = Path(sys.argv[3]).resolve()
MAX_PASSES = sys.argv[4] if len(sys.argv) > 4 else "1"

sys.path.insert(0, str(REPO))

import jax  # noqa: E402
from jax._src import monitoring as jax_monitoring  # noqa: E402

COMPILES: list[tuple[str, float]] = []


def _compile_listener(event: str, duration: float, **kwargs) -> None:
    if "compile" in event:
        COMPILES.append((event, duration))


jax_monitoring.register_event_duration_secs_listener(_compile_listener)

import nova.biot.solve as biotsolve  # noqa: E402
import nova.biot.tiledassembly as tiledassembly  # noqa: E402
import nova.biot.plasmagrid as plasmagrid  # noqa: E402
import nova.biot.plasmawall as plasmawall  # noqa: E402
import nova.frame.framelink as framelink  # noqa: E402

PHASES: dict[str, float] = {}
CALLS: dict[str, int] = {}


def record(name: str, seconds: float) -> None:
    PHASES[name] = PHASES.get(name, 0.0) + seconds
    CALLS[name] = CALLS.get(name, 0) + 1


def instrument(cls, attribute: str, label: str) -> None:
    original = getattr(cls, attribute)

    def probe(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            record(label, time.perf_counter() - started)

    setattr(cls, attribute, probe)


from tests import test_equilibrium_forward_reference as owner  # noqa: E402
from tests import test_magnetics_fit_efit_comparison as study  # noqa: E402

instrument(plasmagrid.PlasmaGrid, "solve", "plasmagrid.solve")
instrument(plasmawall.PlasmaWall, "solve", "plasmawall.solve")

_original_insert = framelink.FrameLink.insert
INSERT_WALL = [0.0]
INSERT_COUNT = [0]


def insert_probe(self, *args, **kwargs):
    rows_before = len(self)
    started = time.perf_counter()
    try:
        return _original_insert(self, *args, **kwargs)
    finally:
        elapsed = time.perf_counter() - started
        if rows_before >= 100:
            INSERT_WALL[0] += elapsed
            INSERT_COUNT[0] += 1


framelink.FrameLink.insert = insert_probe


def _timed(module, attribute: str, label: str) -> None:
    original = getattr(module, attribute)

    def probe(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            record(label, time.perf_counter() - started)

    setattr(module, attribute, probe)


_timed(owner, "cached_machine", "machine.total")
_timed(owner, "build_machine", "machine.build_machine")
_timed(owner, "forward_operator", "operator.forward_operator")
_timed(study, "_problem", "case.problem")

# The plasma-grid solve is a loop of Solve.compute batches, each of
# which evaluates a tile plan through JAX calls. Time each batch and count the
# calls, so a wall that lives in kernel dispatch is distinguishable from one
# that lives in the kernel itself.
TILE_CALLS = [0]
_original_tile_evaluator = tiledassembly.tile_evaluator


def tile_evaluator_probe(*args, **kwargs):
    evaluate = _original_tile_evaluator(*args, **kwargs)

    def counted(*call_args, **call_kwargs):
        TILE_CALLS[0] += 1
        return evaluate(*call_args, **call_kwargs)

    return counted


tiledassembly.tile_evaluator = tile_evaluator_probe

_original_compute = biotsolve.Solve.compute
BATCH_ORDINALS: dict[str, int] = {}


def compute_probe(self, batch):
    TILE_CALLS[0] = 0
    started = time.perf_counter()
    try:
        return _original_compute(self, batch)
    finally:
        elapsed = time.perf_counter() - started
        BATCH_ORDINALS[self.name] = BATCH_ORDINALS.get(self.name, 0) + 1
        record(f"batch.{self.name}", elapsed)
        print(
            f"SOLVE_BATCH name={self.name} n={BATCH_ORDINALS[self.name]} "
            f"segment={batch.segment} lane={batch.lane} "
            f"sources={len(batch.positions)} target={len(self.target)} "
            f"source_total={len(self.source)} tiles={TILE_CALLS[0]} "
            f"s={elapsed:.3f}",
            flush=True,
        )


biotsolve.Solve.compute = compute_probe

print(
    f"PHASE_PROBE repo={REPO} cases={CASES} max_passes={MAX_PASSES} "
    f"module={owner.__file__} device={jax.devices()} backend={jax.default_backend()}",
    flush=True,
)

driver = REPO / "scripts/prototypes/fit_inside_iteration/run.py"
sys.argv = [
    str(driver),
    "--cases",
    CASES,
    "--output",
    str(OUT / "driver-output"),
    "--figures",
    str(OUT / "driver-figures"),
    "--max-passes",
    MAX_PASSES,
]
started = time.perf_counter()
try:
    runpy.run_path(str(driver), run_name="__main__")
except SystemExit as stop:
    if stop.code not in (None, 0):
        print(f"PHASE driver_exit={stop.code}", flush=True)
except BaseException as error:
    print(f"PHASE driver_error={type(error).__name__}: {error}", flush=True)
finally:
    print(f"PROBE_DRIVER_END s={time.perf_counter() - started:.3f}", flush=True)
total = time.perf_counter() - started

print("PHASE_STEP_SUMMARY", flush=True)
for name in sorted(PHASES):
    print(f"PHASE {name} calls={CALLS[name]} total_s={PHASES[name]:.3f}", flush=True)
print(
    f"PHASE insertion calls={INSERT_COUNT[0]} total_s={INSERT_WALL[0]:.3f}",
    flush=True,
)
compile_seconds = sum(duration for _, duration in COMPILES)
print(
    f"PHASE compile events={len(COMPILES)} total_s={compile_seconds:.3f}",
    flush=True,
)
print(f"PHASE total_s={total:.3f}", flush=True)
print("PHASE_DONE", flush=True)
