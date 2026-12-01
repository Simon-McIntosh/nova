#!/bin/bash
# Time one cold stored-MAST-U pre-fit build arm.
#   run_probe.sh <tree> <revision-label> <bound-seconds>
# The machine cache and the driver's output home are private to the job, so
# every arm builds cold.
set -u
TREE="$1"
LABEL="$2"
BOUND="${3:-900}"
DRIVER="${4:-$TREE/scripts/prototypes/cold_build_linear/build_probe.py}"

export TMPDIR=/tmp
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export PYTHONUNBUFFERED=1
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
PY=/home/ITER/mcintos/Code/nova/.venv/bin/python

SCRATCH=$(mktemp -d /tmp/"$USER"-"${SLURM_JOB_ID:-$$}"-XXXX)
cleanup() {
    rm -rf "$SCRATCH"
}
trap cleanup EXIT

mkdir -p "$SCRATCH/data" "$SCRATCH/out"
echo "LOG_HEADER tree=$TREE label=$LABEL bound=${BOUND}s node=$(hostname -s)"
echo "LOG_HEADER revision=$(git -C "$TREE" rev-parse HEAD 2>/dev/null || echo "$LABEL") cwd=$(pwd)"
echo "LOG_HEADER python=$PY driver=$DRIVER platforms=${JAX_PLATFORMS:-default}"
echo "LOG_HEADER data_home=$SCRATCH/data"

XDG_DATA_HOME="$SCRATCH/data" \
NOVA_EFIT_COMPARISON_OUTPUT="$SCRATCH/out" \
PYTHONPATH="$TREE" timeout "$BOUND" "$PY" "$DRIVER" "$TREE" mastu -300
echo "EXIT=$?"