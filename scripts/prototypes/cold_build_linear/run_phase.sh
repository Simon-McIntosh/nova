#!/bin/bash
# Time the stored-MASTU cold pre-fit build to its first fit pass, by phase.
#   run_phase.sh <tree> <label> <bound-seconds> <cases> <passes> <out-dir>
set -u
TREE="$1"
LABEL="$2"
BOUND="${3:-3600}"
CASES="${4:-mastu}"
PASSES="${5:-1}"
OUTDIR="$6"
DRIVER="${7:-$TREE/scripts/prototypes/cold_build_linear/phase_probe.py}"

export TMPDIR=/tmp
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export PYTHONUNBUFFERED=1
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
PY=/home/ITER/mcintos/Code/nova/.venv/bin/python

SCRATCH=$(mktemp -d "/tmp/$USER-${SLURM_JOB_ID:-$$}-XXXX")
trap 'rm -rf "$SCRATCH"' EXIT

mkdir -p "$SCRATCH/data" "$OUTDIR"
echo "LOG_HEADER tree=$TREE label=$LABEL bound=${BOUND}s cases=$CASES passes=$PASSES node=$(hostname -s)"
echo "LOG_HEADER revision=$(git -C "$TREE" rev-parse HEAD 2>/dev/null || echo "$LABEL") cwd=$(pwd)"
echo "LOG_HEADER python=$PY driver=$DRIVER platforms=${JAX_PLATFORMS:-default}"
echo "LOG_HEADER data_home=$SCRATCH/data out=$OUTDIR"

export XDG_DATA_HOME="$SCRATCH/data"
export NOVA_EFIT_COMPARISON_OUTPUT="$SCRATCH/out"
export PYTHONPATH="$TREE"
timeout "$BOUND" "$PY" "$DRIVER" "$TREE" "$CASES" "$OUTDIR" "$PASSES"
echo "EXIT=$?"
