#!/bin/bash
# Run one stored-case phase on the node the scheduler placed it on.
#
# The driver is launched with the shared interpreter directly: uv is never
# invoked on a compute node. On the GPU rung the pinned pre-warm compilation
# cache is served through cache_guard so the first fit pass is not measured
# against a compile.
set -uo pipefail

export TMPDIR=/tmp
PYTHON="${PYTHON:-/home/ITER/mcintos/Code/nova/.venv/bin/python}"
export PYTHONPATH="${REPO}:${REPO}/scripts/h200_test_lane"
export NOVA_MACHINE_CACHE_ROOT="${CACHE_ROOT}"

if [ "${PLATFORM:-cpu}" = "cuda" ]; then
  export JAX_PLATFORMS=cuda,cpu
  export JAX_ENABLE_COMPILATION_CACHE=1
  export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
  export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
  # a device that shares no compiled program with the pinned pre-warm compiles
  # into a directory of its own, named by the submitting script
  export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$("${PYTHON}" -c 'import cache_guard; print(cache_guard.pinned_cache_directory())')}"
  "${PYTHON}" -c 'import cache_guard; cache_guard.emit_header(cache_guard.pinned_cache_directory())'
else
  export JAX_PLATFORMS=cpu
fi

echo "JOB_START $(date -Is) phases=${PHASES:-${PHASE}} host=$(hostname -s)"
status=0
for phase in ${PHASES:-${PHASE}}; do
  "${PYTHON}" -m scripts.prototypes.stored_case_build.run \
    --phase "${phase}" --output "${OUTPUT}" --cells "${CELLS:--300}" \
    --max-passes "${MAX_PASSES:-1}"
  status=$?
  [ "${status}" -ne 0 ] && break
done
echo "JOB_EXIT ${status} $(date -Is)"
exit "${status}"