#!/bin/bash
# Time one cold build arm at an arbitrary revision of a checkout.
#   run_arm_at.sh <checkout> <revision> <bound-seconds>
# The revision is extracted into a private scratch tree; the driver itself is
# taken from the calling checkout, because it instruments from outside the tree
# under test.
set -u
CTX="$1"
REV="$2"
BOUND="${3:-900}"
DRIVER_DIR="$(cd "$(dirname "$0")" && pwd)"

SCRATCH=$(mktemp -d /tmp/"$USER"-"${SLURM_JOB_ID:-$$}"-arm-XXXX)
cleanup() {
    rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$SCRATCH/tree"
if ! git -C "$CTX" archive "$REV" | tar -x -C "$SCRATCH/tree"; then
    echo "ARM_FAILED reason=archive"
    echo "EXIT=1"
    exit 1
fi

"$DRIVER_DIR/run_probe.sh" \
    "$SCRATCH/tree" "$REV" "$BOUND" \
    "$DRIVER_DIR/build_probe.py"