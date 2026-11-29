#!/usr/bin/env bash
# Submit the two-rung stall ladder to an idle compute partition.
#
# A fenced worker sees the shared home read-only, and JAX refuses a cache it
# cannot lock, so every read of the shared forward compile cache fails and the
# active-set Newton-Krylov scan is recompiled from cold: measured at over an
# hour on an all_debug node without finishing one program, against the shared
# cache's own record that the same runtime was compiled on that host days
# earlier.  The payload therefore copies this host's warm cache subtree into a
# writable base inside the run directory before it starts, so the compile is
# read rather than repeated.
#
# Usage: submit_ladder.sh <run-dir> <partition> [nodelist] [memory]
set -euo pipefail

R="${1:?usage: submit_ladder.sh <run-dir> <partition> [nodelist] [memory]}"
PARTITION="${2:?missing partition}"
NODELIST="${3:-}"
MEMORY="${4:-64G}"
shift 4 2>/dev/null || shift $#
if [[ "${1:-}" == "--" ]]; then shift; fi
TARGET_ARGS=("$@")
if ((${#TARGET_ARGS[@]} == 0)); then
  TARGET_ARGS=(--ladder --promotions 12 --out "$R/ladder.json")
fi
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY=/home/ITER/mcintos/Code/nova/.venv/bin/python

mkdir -p "$R/logs"
NODE_ARG=()
if [[ -n "$NODELIST" ]]; then NODE_ARG=(--nodelist="$NODELIST"); fi

PAYLOAD=$(cat <<'INNER'
set -u
H=$(hostname)
UIDN=$(id -u)
BASE="$R/fwd-cache/user-$UIDN/host-$H/nova/jax-compilation"
SOURCE="$HOME/.cache/nova/forward-compilation-cache/user-$UIDN/host-$H/nova/jax-compilation"
mkdir -p "$BASE"
if [[ -d "$SOURCE" ]]; then
  cp -an "$SOURCE/." "$BASE/" || true
  printf 'warm cache entries copied from %s\n' "$SOURCE"
else
  printf 'no shared cache subtree for host %s\n' "$H"
fi
export NOVA_FORWARD_COMPILATION_CACHE_ROOT="$R/fwd-cache"
export TMPDIR=/tmp JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/mpl
export PYTHONPATH="$W"
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
cd "$W"
# shellcheck disable=SC2086
"$PY" scripts/prototypes/stall_trace_at_head/measure_trace.py $TARGET_STRING
STATUS=$?
printf 'EXIT=%s\n' "$STATUS"
exit "$STATUS"
INNER
)

TARGET_STRING=$(printf '%q ' "${TARGET_ARGS[@]}")
sbatch --partition="$PARTITION" "${NODE_ARG[@]}" \
  --cpus-per-task=8 --mem="$MEMORY" --job-name=stall-ladder \
  --output="$R/logs/ladder-${PARTITION}-$(date +%H%M%S).log" \
  --wrap="export R=$R W=$W PY=$PY TARGET_STRING='$TARGET_STRING'; $PAYLOAD"