"""Measure the kernel-backed topology read against the persistent cache.

One process builds the read's operands at one cell count, lowers and compiles
``jax.jit(read)``, calls it once, and records the first call's wall, the
executable's serialized size and the process peak host memory. The receipt also
carries the cache guard's own hit and miss rows, so a warm load that paid a
compile is visible rather than reported as a fast first call.

The three roles are the load clause's three arms:

``fill``
    compile the program cold into the configured cache root, recording the
    cold compile beside the first call. The run declares itself a pre-warm, so
    its misses are the deliverable and its budget is not enforced.
``load``
    read the same program from a cache root a ``fill`` populated, in a fresh
    process, with the miss budget at zero. The first call, the executable size
    and the peak host memory are the three bounded numbers.
``control``
    the same load with the cache root on a directory created empty. It must
    record a miss and exit nonzero, so a cold start cannot pass for a warm
    load.

``lower`` builds and lowers the operands without compiling, which is what a CPU
node can verify; ``check`` reads receipts a load wrote and reports whether each
one meets the clause. The driver at ``run_job.sh`` runs the arms in the order
the clause needs, each in its own process.

``compile`` compiles a read and never executes it, recording the executable's
own memory analysis. ``buffers`` reads the XLA dumps that compile wrote and
reports the largest allocations with the HLO instruction that defines each,
joined to that instruction's source metadata.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
from time import perf_counter

from nova.jax.config import configure_dtypes

configure_dtypes()

import jax  # noqa: E402

TREE = Path(__file__).resolve().parents[3]

READ_CELLS = (24, 48, 96, 132, 300, 550)
SECOND_BOUND = 60.0
EXECUTABLE_BOUND = 50_000_000
MEMORY_BOUND = 64 * (2**30)


def revision() -> str:
    """Return the revision of the tree under test."""
    completed = subprocess.run(
        ["git", "-C", str(TREE), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip()


def peak_rss_bytes() -> int:
    """Return this process's peak resident set size so far."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def operands(cells: int):
    """Build the read's operands exactly as the read qualification does.

    The analytic limited case, its realised hex carrier and the kernel-backed
    total field are the same objects the read's qualification rows build, so a
    row compiled here is the program a test process requests at that count.
    """
    from tests.equilibrium import test_topology_read as source
    from nova.equilibrium.topology import TopologyConvention

    oracle, total, wall, _, _ = source._analytic_inputs("limited")
    geometry = source._realised_hex_geometry(wall, cells)
    field = source._kernel_backed_field("limited", oracle, total, geometry)
    return (
        field,
        geometry,
        TopologyConvention.from_cocos(17, 1.0),
        source.TopologyPolicy(),
    )


def configure_cache() -> dict:
    """Select the persistent cache root the launch recipe names."""
    from nova.jax import config

    devices = jax.devices()
    selected = config.configure_persistent_compilation_cache(
        config.default_persistent_compilation_cache_root()
    )
    jax.config.update("jax_enable_compilation_cache", True)
    return {
        "device": devices[0].device_kind if devices else "none",
        "platform": devices[0].platform if devices else "none",
        "device_count": len(devices),
        "cache_root": str(selected.root),
        "cache_directory": str(selected.directory),
        "version_key": selected.version_key,
        "cache_enabled": bool(jax.config.jax_compilation_cache_dir),
    }


def lower_only(arguments: argparse.Namespace) -> int:
    """Build and lower one arm without compiling, for a CPU node's check."""
    from nova.equilibrium.topology import read

    tuple_operands = operands(arguments.cells)
    started = perf_counter()
    lowered = jax.jit(read).lower(*tuple_operands)
    receipt = {
        "role": "lower",
        "cells": arguments.cells,
        "revision": revision(),
        "device": str(jax.devices()[0]),
        "lower_seconds": round(perf_counter() - started, 3),
        "stablehlo_bytes": len(lowered.as_text().encode()),
    }
    print("LOWERED_TOPOLOGY_READ=" + json.dumps(receipt, sort_keys=True), flush=True)
    return 0


def measure(arguments: argparse.Namespace) -> int:
    """Compile, call once and record one arm's load-clause facts."""
    import cache_guard
    from nova.equilibrium.topology import read

    header = configure_cache()
    if header["platform"] != "gpu":
        print(
            "REFUSING_NON_GPU_DEVICE platform=%s device=%s"
            % (header["platform"], header["device"]),
            flush=True,
        )
        return 2
    cache_guard.install()
    ledger = cache_guard.ledger()
    started_inputs = perf_counter()
    tuple_operands = operands(arguments.cells)
    inputs_seconds = perf_counter() - started_inputs
    jax.clear_caches()
    started = perf_counter()
    lowered = jax.jit(read).lower(*tuple_operands)
    lower_seconds = perf_counter() - started
    started = perf_counter()
    executable = lowered.compile()
    compile_seconds = perf_counter() - started
    assert executable.runtime_executable() is not None
    started = perf_counter()
    result = executable(*tuple_operands)
    jax.block_until_ready(result)
    execute_seconds = perf_counter() - started
    first_call = lower_seconds + compile_seconds + execute_seconds
    first_peak = peak_rss_bytes()
    receipt = {
        "role": arguments.role,
        "cells": arguments.cells,
        "revision": revision(),
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "node": socket.gethostname(),
        **header,
        "inputs_seconds": round(inputs_seconds, 3),
        "lower_seconds": round(lower_seconds, 3),
        "compile_seconds": round(compile_seconds, 3),
        "execute_seconds": round(execute_seconds, 3),
        "first_call_seconds": round(first_call, 3),
        "first_call_peak_rss_bytes": first_peak,
        "executable_bytes": len(executable.runtime_executable().serialize()),
        "generated_code_bytes": (
            executable.memory_analysis().generated_code_size_in_bytes
        ),
        "valid": bool(result.valid),
        "qualified": bool(result.qualified),
    }
    console = cache_guard.emit_receipt(
        version_key=header["version_key"], revision=receipt["revision"]
    )
    receipt["hits"] = console["hits"]
    receipt["misses"] = console["misses"]
    receipt["miss_budget"] = console["miss_budget"]
    receipt["marker"] = console["marker"]
    receipt["unpersisted_misses"] = console["unpersisted_misses"]
    receipt["served_directory"] = console["served_directory"]
    receipt["served_entries"] = console["served_entries"]
    receipt["compile_ledger_seconds"] = round(ledger.compile_seconds(), 3)
    if arguments.receipt:
        Path(arguments.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print("MEASURED_TOPOLOGY_READ=" + json.dumps(receipt, sort_keys=True), flush=True)
    return arm_status(receipt, arguments.role)


def arm_status(receipt: dict, role: str) -> int:
    """Return the exit status one arm's own facts require.

    A miss over budget, or a compile the cache could not persist, fails
    whatever the role. A ``load`` additionally meets the three bounded numbers;
    a ``fill`` is the cold compile and carries no bound.
    """
    if receipt["unpersisted_misses"]:
        return 1
    budget = receipt["miss_budget"]
    if budget is not None and receipt["misses"] > budget:
        print(
            "LOAD_CLAUSE_REFUSED misses=%d budget=%d cell=%d"
            % (receipt["misses"], budget, receipt["cells"]),
            flush=True,
        )
        return 1
    if role != "load":
        return 0
    failures = []
    if receipt["first_call_seconds"] > SECOND_BOUND:
        failures.append("first_call_seconds=%s" % receipt["first_call_seconds"])
    if receipt["executable_bytes"] > EXECUTABLE_BOUND:
        failures.append("executable_bytes=%s" % receipt["executable_bytes"])
    if receipt["first_call_peak_rss_bytes"] > MEMORY_BOUND:
        failures.append(
            "first_call_peak_rss_bytes=%s" % receipt["first_call_peak_rss_bytes"]
        )
    if failures:
        print(
            "LOAD_CLAUSE_REFUSED cells=%d %s" % (receipt["cells"], " ".join(failures)),
            flush=True,
        )
        return 1
    return 0


def check(arguments: argparse.Namespace) -> int:
    """Report whether each named load receipt meets the clause."""
    failed = 0
    for path in arguments.receipt:
        receipt = json.loads(Path(path).read_text())
        status = arm_status(receipt, "load")
        print(
            "LOAD_RECEIPT cells=%s misses=%s first_call_seconds=%s "
            "executable_bytes=%s peak_rss_bytes=%s marker=%s status=%d path=%s"
            % (
                receipt.get("cells"),
                receipt.get("misses"),
                receipt.get("first_call_seconds"),
                receipt.get("executable_bytes"),
                receipt.get("first_call_peak_rss_bytes"),
                receipt.get("marker"),
                status,
                path,
            ),
            flush=True,
        )
        if status:
            failed += 1
    return 1 if failed else 0


def _memory_fields(analysis) -> dict | None:
    """Return the executable's memory analysis as plain fields."""
    if analysis is None:
        return None
    if hasattr(analysis, "_asdict"):
        return {str(k): v for k, v in analysis._asdict().items()}
    if hasattr(analysis, "__dict__"):
        return {str(k): v for k, v in vars(analysis).items()}
    return {"repr": repr(analysis)}


def compile_only(arguments: argparse.Namespace) -> int:
    """Compile one arm and record its own memory analysis, never executing it.

    Compilation is where XLA decides the device buffers, so the sizes an
    execution would request are fixed here. No call is made, so a program that
    cannot fit still reports what it asked for.
    """
    from nova.equilibrium.topology import read

    device = jax.devices()[0] if jax.devices() else None
    started_inputs = perf_counter()
    tuple_operands = operands(arguments.cells)
    inputs_seconds = perf_counter() - started_inputs
    jax.clear_caches()
    started = perf_counter()
    lowered = jax.jit(read).lower(*tuple_operands)
    lower_seconds = perf_counter() - started
    started = perf_counter()
    executable = lowered.compile()
    compile_seconds = perf_counter() - started
    analysis = _memory_fields(executable.memory_analysis())
    cost = executable.cost_analysis() or [{}]
    receipt = {
        "role": "compile",
        "cells": arguments.cells,
        "revision": revision(),
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "node": socket.gethostname(),
        "platform": getattr(device, "platform", "none"),
        "device": getattr(device, "device_kind", "none"),
        "inputs_seconds": round(inputs_seconds, 3),
        "lower_seconds": round(lower_seconds, 3),
        "compile_seconds": round(compile_seconds, 3),
        "compile_peak_rss_bytes": peak_rss_bytes(),
        "memory_analysis": analysis,
        "flops": cost[0].get("flops"),
        "bytes_analysis": cost[0].get("bytes accessed"),
        "dump_directory": os.environ.get("XLA_DUMP_DIR"),
    }
    if arguments.receipt:
        Path(arguments.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print("COMPILED_TOPOLOGY_READ=" + json.dumps(receipt, sort_keys=True), flush=True)
    return 0


SHAPE_TOKEN = re.compile(r"[a-z][a-z0-9_]*\[[^\]]*\]")
ALLOCATION_LINE = re.compile(r"^allocation (\d+): size (\d+)")
DEFINED_AT = re.compile(r"defined at %([A-Za-z0-9_.-]+)")
INSTRUCTION = re.compile(r"^\s*(?:ROOT\s+)?%([A-Za-z0-9_.-]+) = (.*)$", re.DOTALL)
METADATA = re.compile(r"metadata=\{(.*)\}", re.DOTALL)
METADATA_OP_NAME = re.compile(r'op_name="?([^",}\s]*)"?')
METADATA_FILE = re.compile(r'source_file="([^"]*)"')
METADATA_NUMBER = re.compile(r"(source_line|source_column|stack_frame_id)=(\d+)")


def _instruction_metadata(dump_text: str) -> dict:
    """Map each HLO instruction name to its shape, opcode and source metadata."""
    chunks = re.split(r"\n(?=\s*(?:ROOT\s+)?%[A-Za-z0-9_.-]+ = )", dump_text)
    table = {}
    for chunk in chunks:
        match = INSTRUCTION.match(chunk)
        if not match:
            continue
        name, body = match.group(1), match.group(2)
        record = {"instruction": name}
        shape = SHAPE_TOKEN.search(body)
        if shape:
            record["shape"] = shape.group(0)
            after = re.sub(r"^\s*\{[^}]*\}", "", body[shape.end() :])
            record["opcode"] = after.split(")")[0].split("(")[0].strip()
        metadata = METADATA.search(body)
        if metadata:
            text = metadata.group(1)
            op_name = METADATA_OP_NAME.search(text)
            if op_name:
                record["op_name"] = op_name.group(1)
            file = METADATA_FILE.search(text)
            if file:
                record["source_file"] = file.group(1)
            for field, value in METADATA_NUMBER.findall(text):
                record[field] = int(value)
        table[name] = record
    return table


def _source(hlo: dict) -> dict:
    """Return the Python location an operation was traced from, when printed."""
    file = hlo.get("source_file")
    if not file:
        return {}
    return {
        "file": file.rsplit("/", 1)[-1],
        "path": file,
        "line": int(hlo.get("source_line") or 0) or None,
        "column": int(hlo.get("source_column") or 0) or None,
    }


def _buffer_assignment(path: Path) -> list[dict]:
    """Return one record per allocation, keyed to its defining instruction."""
    records = []
    current = None
    for line in path.read_text(errors="replace").splitlines():
        allocation = ALLOCATION_LINE.match(line.strip())
        if allocation:
            current = {
                "allocation": int(allocation.group(1)),
                "bytes": int(allocation.group(2)),
                "shape": None,
                "instruction": None,
            }
            records.append(current)
            continue
        if current is None:
            continue
        if current["shape"] is None:
            shape = SHAPE_TOKEN.search(line)
            if shape:
                current["shape"] = shape.group(0)
        if current["instruction"] is None:
            defined = DEFINED_AT.search(line)
            if defined:
                current["instruction"] = defined.group(1)
    return records


def buffers(arguments: argparse.Namespace) -> int:
    """Report the largest allocations of a dumped compile with its HLO source."""
    directory = Path(arguments.dump)
    assignment_files = [
        path
        for path in sorted(directory.rglob("*buffer-assignment.txt"))
        if "buffer-assignment-values" not in path.name
    ]
    # The read's own module. A small conversion module's allocation is a
    # different program, so reporting it in the read's place would name the
    # wrong program's buffers as the answer.
    named = [path for path in assignment_files if arguments.module in path.name]
    if not named:
        print(
            "NO_BUFFER_ASSIGNMENT dump=%s module=%s other_modules=%s"
            % (
                directory,
                arguments.module,
                json.dumps(
                    [str(path.relative_to(directory)) for path in assignment_files]
                ),
            ),
            flush=True,
        )
        return 1
    assignment_files = named
    text_files = [
        path
        for path in sorted(directory.rglob("*.txt"))
        if ("before_optimizations" in path.name or "after_optimizations" in path.name)
        and "buffer-assignment" not in path.name
        and (not named or "jit_read" in path.name)
    ]
    # A later pass redefines an instruction with its own location, so the
    # optimized text is read last.
    text_files.sort(key=lambda path: "after_optimizations" in path.name)
    inventory = [
        {"path": str(path.relative_to(directory)), "bytes": path.stat().st_size}
        for path in sorted(directory.rglob("*buffer-assignment*.txt"))
        + sorted(directory.rglob("*memory-usage-report*"))
    ]
    if not assignment_files:
        print(
            "NO_BUFFER_ASSIGNMENT dump=%s files=%s"
            % (directory, json.dumps([row["path"] for row in inventory])),
            flush=True,
        )
        return 1
    metadata = {}
    for path in text_files:
        metadata.update(_instruction_metadata(path.read_text(errors="replace")))
    candidates = [
        (sum(row["bytes"] for row in rows), path, rows)
        for path in assignment_files
        for rows in (_buffer_assignment(path),)
    ]
    total_bytes, assignment, records = max(candidates, key=lambda row: row[0])
    for record in records:
        record["hlo"] = metadata.get(record["instruction"] or "", {})
        record["dtype"] = (record["shape"] or record["hlo"].get("shape", "")).split(
            "["
        )[0] or None
        record["source"] = _source(record["hlo"])
    largest = sorted(records, key=lambda row: row["bytes"], reverse=True)
    receipt = {
        "dump": str(directory),
        "assignment_file": str(assignment.relative_to(directory)),
        "text_files": [str(path.relative_to(directory)) for path in text_files],
        "inventory": inventory,
        "allocation_count": len(records),
        "total_bytes": total_bytes,
        "largest": largest[: arguments.top],
    }
    if arguments.receipt:
        Path(arguments.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "BUFFER_LARGEST=" + json.dumps(receipt["largest"], sort_keys=True), flush=True
    )
    for rank, row in enumerate(receipt["largest"], start=1):
        source = row["source"]
        print(
            "BUFFER_ROW rank=%d bytes=%d dtype=%s shape=%s instruction=%s "
            "op_name=%s source=%s:%s"
            % (
                rank,
                row["bytes"],
                row["dtype"],
                row["shape"],
                row["instruction"],
                row["hlo"].get("op_name"),
                source.get("file"),
                source.get("line"),
            ),
            flush=True,
        )
    print(
        "BUFFER_TOTALS allocations=%d total_bytes=%d total_gib=%.2f"
        % (
            receipt["allocation_count"],
            receipt["total_bytes"],
            receipt["total_bytes"] / 2**30,
        ),
        flush=True,
    )
    head = assignment.read_text(errors="replace").splitlines()
    print("ASSIGNMENT_HEAD=" + json.dumps(head[:8]), flush=True)
    return 0


ITEM_BYTES = {
    "pred": 1,
    "s4": 1,
    "u4": 1,
    "s8": 1,
    "u8": 1,
    "f8e4m3fn": 1,
    "f8e5m2": 1,
    "s16": 2,
    "u16": 2,
    "f16": 2,
    "bf16": 2,
    "s32": 4,
    "u32": 4,
    "f32": 4,
    "s64": 8,
    "u64": 8,
    "f64": 8,
    "c64": 16,
    "c128": 32,
}


def shape_bytes(shape: str | None) -> int | None:
    """Return the bytes one value of a printed HLO shape occupies."""
    if not shape or "[" not in shape:
        return None
    dtype, _, extent = shape.partition("[")
    item = ITEM_BYTES.get(dtype)
    if item is None:
        return None
    extent = extent.split("]")[0]
    count = 1
    for part in extent.split(","):
        part = part.split("<=?")[-1].strip()
        if not part:
            continue
        if part in ("?", "<=?"):
            return None
        try:
            count *= int(part)
        except ValueError:
            return None
    return count * item


def demand(arguments: argparse.Namespace) -> int:
    """Report where a dumped module's unfinished value demand is created.

    The pre-optimization module is the read's whole dataflow before fusion and
    rematerialization, so grouping it by traced source line names the
    operation that creates the materialisation rather than the pass that
    later moves it.
    """
    directory = Path(arguments.dump)
    texts = [
        path
        for path in sorted(directory.rglob("*before_optimizations.txt"))
        if arguments.module in path.name
    ]
    if not texts:
        print("NO_PREOPT_MODULE dump=%s" % directory, flush=True)
        return 1
    groups = {}
    instructions = 0
    total = 0
    for path in texts:
        for name, record in _instruction_metadata(
            path.read_text(errors="replace")
        ).items():
            size = shape_bytes(record.get("shape"))
            if size is None:
                continue
            source = _source(record)
            key = (
                source.get("file"),
                source.get("line"),
                source.get("column"),
                record.get("op_name"),
            )
            row = groups.setdefault(key, {"instructions": 0, "bytes": 0, "shapes": {}})
            row["instructions"] += 1
            row["bytes"] += size
            shapes = row["shapes"]
            shapes[record["shape"]] = shapes.get(record["shape"], 0) + 1
            instructions += 1
            total += size
    ranked = sorted(
        (
            {
                "file": key[0],
                "line": key[1],
                "column": key[2],
                "op_name": key[3],
                "instructions": row["instructions"],
                "bytes": row["bytes"],
                "largest_shapes": sorted(
                    row["shapes"].items(), key=lambda pair: pair[1], reverse=True
                )[:3],
            }
            for key, row in groups.items()
        ),
        key=lambda row: row["bytes"],
        reverse=True,
    )
    receipt = {
        "dump": str(directory),
        "modules": [str(path.relative_to(directory)) for path in texts],
        "instructions": instructions,
        "total_bytes": total,
        "largest": ranked[: arguments.top],
    }
    if arguments.receipt:
        Path(arguments.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "DEMAND_TOTAL instructions=%d total_bytes=%d total_gib=%.2f"
        % (
            receipt["instructions"],
            receipt["total_bytes"],
            receipt["total_bytes"] / 2**30,
        ),
        flush=True,
    )
    for rank, row in enumerate(receipt["largest"], start=1):
        print(
            "DEMAND_ROW rank=%d source=%s:%s bytes=%d gib=%.2f instructions=%d "
            "op_name=%s shapes=%s"
            % (
                rank,
                row["file"],
                row["line"],
                row["bytes"],
                row["bytes"] / 2**30,
                row["instructions"],
                row["op_name"],
                json.dumps(row["largest_shapes"]),
            ),
            flush=True,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler, help_text in (
        ("fill", measure, "compile one arm cold into the configured cache"),
        ("load", measure, "call one arm once against a populated cache"),
        ("control", measure, "call one arm once against an empty cache"),
        ("lower", lower_only, "build and lower one arm without compiling"),
        ("compile", compile_only, "compile one arm and record its memory analysis"),
        ("buffers", buffers, "report the largest dumped buffer allocations"),
        ("demand", demand, "report the traced operations that carry a dump's demand"),
        ("check", check, "report whether load receipts meet the clause"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(handler=handler)
        if name == "check":
            command.add_argument("--receipt", action="append", required=True)
        elif name in ("buffers", "demand"):
            command.add_argument("--dump", required=True)
            command.add_argument("--top", type=int, default=10)
            command.add_argument("--receipt", default=None)
            command.add_argument("--module", default="jit_read")
        else:
            command.add_argument("--cells", type=int, choices=READ_CELLS, required=True)
            if name != "lower":
                command.add_argument(
                    "--receipt", required=True, help="JSON receipt to write"
                )
            if name in ("fill", "load", "control"):
                command.add_argument("--role", default=name, help="name this process")
    arguments = parser.parse_args()
    return arguments.handler(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
