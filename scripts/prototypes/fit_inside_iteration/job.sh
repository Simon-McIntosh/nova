#!/bin/bash
# Run the stored imas-efit cases and the Solov'ev known state through the fit
# inside the equilibrium iteration at a long pass budget, in sequence inside one
# allocation, and write the per-case table, per-pass history and line-contour
# panels.
#
# Launched with the shared interpreter directly: uv is never invoked on a
# compute node. The fixture machine is read from the shared persistent store
# (nova.database.filepath.machine_cache_root); NOVA_MACHINE_CACHE_ROOT is left
# unset so the shared store is the one served rather than an isolated cold build.
#
# Environment (set by the submitter):
#   REPO      worktree root the driver is imported from
#   OUTPUT    directory for the per-case JSON and result table
#   FIGURES   directory the painters write their panels into
#   CASES     comma-separated case list (default: solovev,tcv,mastu,iter-stored)
#   MAX_PASSES, FLUX_TOLERANCE  optional overrides
set -uo pipefail

export TMPDIR=/tmp
REPO="${REPO:?REPO must name the worktree root}"
PYTHON="${PYTHON:-/home/ITER/mcintos/Code/nova/.venv/bin/python}"
OUTPUT="${OUTPUT:?OUTPUT must name the run output directory}"
FIGURES="${FIGURES:?FIGURES must name the figures directory}"
CASES="${CASES:-solovev,tcv,mastu,iter-stored}"
MAX_PASSES="${MAX_PASSES:-500}"
FLUX_TOLERANCE="${FLUX_TOLERANCE:-1.0e-10}"

export PYTHONPATH="${REPO}"
# an inherited flag duplicated with an explicit one makes uv die before Python;
# no uv is used here, but the variables are cleared so the payload does not
# depend on the launcher's environment
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH

export JAX_PLATFORMS=cuda,cpu
export JAX_ENABLE_COMPILATION_CACHE=1
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0

mkdir -p "${OUTPUT}" "${FIGURES}"
echo "JOB_START $(date -Is) host=$(hostname -s) rev=$(git -C "${REPO}" rev-parse HEAD)"

"${PYTHON}" "${REPO}/scripts/prototypes/fit_inside_iteration/run.py" \
  --cases "${CASES}" \
  --max-passes "${MAX_PASSES}" \
  --flux-tolerance "${FLUX_TOLERANCE}" \
  --output "${OUTPUT}" \
  --figures "${FIGURES}"
status=$?

echo "JOB_EXIT ${status} $(date -Is)"
exit "${status}"