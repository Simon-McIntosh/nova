"""Report the argument and output bytes a dumped module declares.

The entry computation's layout fixes the argument and output buffers, so those
two figures are readable from a dump even when the compile that wrote it never
reached the buffer assigner. Only the temporary bytes need a finished compile.
The module's opening line carries the layout, so a bounded read suffices and a
multi-hundred-megabyte dump is not read whole.

The layout prints one tuple holding every parameter followed by every output,
and the two `allow_spmd_sharding_propagation_to_*` lists that follow it give the
counts, so the split between them is read rather than guessed.
"""

import argparse
import re
import sys
from pathlib import Path

ITEM_BYTES = {
    "pred": 1,
    "s8": 1,
    "u8": 1,
    "s16": 2,
    "u16": 2,
    "f32": 4,
    "s32": 4,
    "u32": 4,
    "f64": 8,
    "s64": 8,
    "u64": 8,
}
HEADER_BYTES = 1 << 16
LAYOUT = re.compile(r"entry_computation_layout=\{(.*?)\}, allow_spmd")
FLAGS = re.compile(r"to_parameters=\{([^}]*)\}.*?to_output=\{([^}]*)\}", re.S)
TENSOR = re.compile(r"[a-z]+[0-9]*\[[0-9,x]*\]")


def _bytes_for(tensor: str) -> int:
    """The byte count one tensor occupies, from its dtype and shape."""
    body = tensor.split("[")
    items = ITEM_BYTES.get(body[0])
    if items is None or len(body) != 2:
        raise SystemExit("unreadable tensor %r" % tensor)
    count = 1
    for dim in body[1].rstrip("]").split(","):
        if dim:
            count *= int(dim)
    return count * items


def signature(path: Path) -> dict:
    """The parameters and outputs a module's entry layout declares."""
    head = path.open("r", errors="replace").read(HEADER_BYTES).replace("\n", " ")
    layout = LAYOUT.search(head)
    flags = FLAGS.search(head)
    if layout is None or flags is None:
        raise SystemExit("%s declares no entry layout" % path.name)
    tensors = TENSOR.findall(layout.group(1))
    parameters = [item.strip() for item in flags.group(1).split(",")]
    parameters = sum(1 for item in parameters if item == "true")
    outputs = [item.strip() for item in flags.group(2).split(",")]
    outputs = sum(1 for item in outputs if item == "true")
    if parameters + outputs != len(tensors):
        raise SystemExit(
            "%s layout holds %d tensors" % (path.name, len(tensors))
            + " but its flags name %d parameters and %d outputs" % (parameters, outputs)
        )
    return {
        "arguments": [(_bytes_for(item), item) for item in tensors[:parameters]],
        "outputs": [(_bytes_for(item), item) for item in tensors[parameters:]],
    }


def report(dump: Path, name: str) -> int:
    modules = sorted(dump.glob("*%s.before_optimizations.txt" % name))
    if not modules:
        print("NO_MODULE dump=%s" % dump)
        return 1
    for path in modules:
        found = signature(path)
        print(
            "SIGNATURE dump=%s arguments=%d argument_bytes=%d"
            " outputs=%d output_bytes=%d"
            % (
                dump.name,
                len(found["arguments"]),
                sum(item[0] for item in found["arguments"]),
                len(found["outputs"]),
                sum(item[0] for item in found["outputs"]),
            )
        )
        for size, tensor in sorted(found["arguments"], reverse=True)[:5]:
            print(
                "SIGNATURE_ARGUMENT dump=%s tensor=%s bytes=%d"
                % (dump.name, tensor, size)
            )
        for size, tensor in sorted(found["outputs"], reverse=True)[:3]:
            print(
                "SIGNATURE_OUTPUT dump=%s tensor=%s bytes=%d"
                % (dump.name, tensor, size)
            )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump")
    parser.add_argument("--name", default="jit_read")
    arguments = parser.parse_args(argv)
    return report(Path(arguments.dump), arguments.name)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
