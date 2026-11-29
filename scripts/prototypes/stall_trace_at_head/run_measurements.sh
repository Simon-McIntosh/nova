#!/usr/bin/env bash
# Re-run the MAST 21978/35 pure stall trace on the production budget at both
# ladder rungs.  Each step writes its own log whose first lines name the
# revision, the tree and the command, and whose last line is a bare EXIT=<code>.
#
# Usage: run_measurements.sh <run-dir>
# Env:   NOVA_ROOT (default /home/ITER/mcintos/Code/nova) names the shared venv.
set -u

R="${1:?usage: run_measurements.sh <run-dir>}"
NOVA_ROOT="${NOVA_ROOT:-/home/ITER/mcintos/Code/nova}"
PY="$NOVA_ROOT/.venv/bin/python"

export TMPDIR=/tmp
export JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD"
export MPLCONFIGDIR="$R/mpl-cache"
export NOVA_COMPILATION_CACHE_ROOT="$R/jax-cache"
export NUMBA_CACHE_DIR="$R/numba-cache"
export XDG_CACHE_HOME="$R/xdg-cache"
mkdir -p "$MPLCONFIGDIR" "$NOVA_COMPILATION_CACHE_ROOT" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$R/logs"

REVISION="$(git rev-parse HEAD)"
TREE="$(pwd)"

step() {
    local name="$1"
    shift
    local log="$R/logs/$name.log"
    {
        printf '# revision: %s\n' "$REVISION"
        printf '# tree: %s\n' "$TREE"
        printf '# command: %s\n' "$*"
        printf '# python: %s\n' "$PY"
    } > "$log"
    "$@" >> "$log" 2>&1
    local status=$?
    printf 'EXIT=%s\n' "$status" >> "$log"
    return $status
}

step stride-33-promotions12 \
    "$PY" scripts/prototypes/stall_trace_at_head/measure_trace.py \
    --promotions 12 --out "$R/stride-33-promotions12.json"

step full-65-promotions12 \
    "$PY" scripts/prototypes/stall_trace_at_head/measure_trace.py \
    --grid-points 65 --promotions 12 --out "$R/full-65-promotions12.json"