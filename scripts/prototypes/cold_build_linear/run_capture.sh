#!/bin/bash
# Capture the stored-case coupling blocks at one revision of a checkout.
#   run_capture.sh <checkout> <revision> <output.npz> <bound-seconds>
# The revision is extracted into a private scratch tree, so the capture is cold;
# the capture driver is taken from the calling checkout because it instruments
# from outside the tree under test.
set -u
CTX="$1"
REV="$2"
OUT="$3"
BOUND="${4:-3600}"
DRIVER_DIR="$(cd "$(dirname "$0")" && pwd)"

SCRATCH=$(mktemp -d /tmp/"$USER"-"${SLURM_JOB_ID:-$$}"-cap-XXXX)
cleanup() {
    rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$SCRATCH/tree" "$SCRATCH/data" "$SCRATCH/out"
if ! git -C "$CTX" archive "$REV" | tar -x -C "$SCRATCH/tree"; then
    echo "CAPTURE_FAILED reason=archive"
    echo "EXIT=1"
    exit 1
fi

export TMPDIR=/tmp
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export PYTHONUNBUFFERED=1
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XDG_DATA_HOME="$SCRATCH/data"
export NOVA_EFIT_COMPARISON_OUTPUT="$SCRATCH/out"
export PYTHONPATH="$SCRATCH/tree"
PY=/home/ITER/mcintos/Code/nova/.venv/bin/python

echo "LOG_HEADER tree=$SCRATCH/tree revision=$REV node=$(hostname -s) out=$OUT"
timeout "$BOUND" "$PY" "$DRIVER_DIR/machine_capture.py" "$SCRATCH/tree" mastu "$OUT"
echo "EXIT=$?"