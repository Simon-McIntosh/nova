#!/usr/bin/env bash
#
# One H200 job measuring the kernel-backed topology read against a private
# cache filled inside the job.
#
# usage: run_job.sh OUTPUT_DIRECTORY
#
# The steps run in the order the load clause needs, each in its own fresh
# process:
#
#   fill      compile the read at 132, 300 and 550 cells cold into a cache root
#             created empty under this job's scratch directory, recording each
#             arm's cold compile and the executable size it produced.
#   load      read each arm from that root in a fresh process with the miss
#             budget at zero. The first call, the error message and the peak
#             host memory are the clause's three bounded numbers.
#   check     read the three load receipts and report whether each one meets
#             the clause with no miss recorded.
#   control   the same three loads with the cache root on a directory created
#             empty. Each must record a miss and exit nonzero, and the check
#             over those receipts must fail too.
#
# The scratch directory is created under /tmp by this script and removed
# through its own EXIT trap. Nothing is written, moved or removed under shared
# storage: the pinned root is read only when a step is pointed at it, and every
# cache root a step fills is under the job's own scratch directory.
#
# `NOVA_READ_CACHE_MODE` selects the cache root the `load` step reads:
# `job-local` (the default) reads the root the `fill` step populated, and
# `pinned` reads `NOVA_COMPILATION_CACHE_ROOT` as it stands, which is what the
# pinned pre-warm job fills. `NOVA_READ_CELLS` narrows the arms measured.

set -uo pipefail

readonly OUT=${1:?usage: run_job.sh OUTPUT_DIRECTORY}
readonly HERE="$(dirname "$(realpath -e -- "${BASH_SOURCE[0]}")")"
readonly REPO="$(realpath -e -- "${HERE}/../../..")"
readonly LANE="${REPO}/scripts/h200_test_lane"
readonly DRIVER="${HERE}/measure.py"
readonly PYTHON=/home/ITER/mcintos/Code/nova/.venv/bin/python
readonly REVISION="$(git -C "${REPO}" rev-parse HEAD)"
readonly CELLS="${NOVA_READ_CELLS:-132 300 550}"
readonly CACHE_MODE="${NOVA_READ_CACHE_MODE:-job-local}"

JOB_DIR="$(mktemp -d "/tmp/topology-read-${SLURM_JOB_ID:-$$}-XXXXXX")" || {
  printf 'SCRATCH_FAILED\n'
  printf 'EXIT=%s\n' 2
  exit 2
}
trap 'rm -rf -- "${JOB_DIR}"' EXIT

mkdir -p -- "${OUT}/fill" "${OUT}/load" "${OUT}/control"

export TMPDIR=/tmp
export PYTHONPATH="${REPO}:${LANE}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu
export JAX_ENABLE_COMPILATION_CACHE=1
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0

run_log() {
  local log=$1
  shift
  {
    printf '# revision=%s tree=%s\n' "${REVISION}" "${REPO}"
    printf '# command=%s\n' "$*"
  } > "${log}"
  "$@" >> "${log}" 2>&1
  local code=$?
  printf 'EXIT=%s\n' "${code}" >> "${log}"
  return "${code}"
}

printf 'JOB_ID=%s\n' "${SLURM_JOB_ID:-local}"
printf 'NODE=%s\n' "$(hostname)"
printf 'PARTITION=%s\n' "${SLURM_JOB_PARTITION:-unknown}"
printf 'REVISION=%s\n' "${REVISION}"
printf 'TREE=%s\n' "${REPO}"
printf 'OUT=%s\n' "${OUT}"
printf 'SCRATCH=%s\n' "${JOB_DIR}"
printf 'CACHE_MODE=%s\n' "${CACHE_MODE}"
"${PYTHON}" -c 'import jax; print("DEVICES=%s" % [d.device_kind for d in jax.devices()])' 2>&1 | tail -1
printf '\n'

status=0

# One root per arm, under the job's own scratch directory.
fill_root() {
  printf '%s/fill/%s' "${JOB_DIR}" "$1"
}

# The warm load reads the root a fill populated, or the pinned root as it
# stands in pinned mode; the control always gets a root created empty here, so
# a cold start cannot pass for a warm load under either mode.
warm_root() {
  if [[ "${CACHE_MODE}" == 'pinned' ]]; then
    printf '%s' "${NOVA_COMPILATION_CACHE_ROOT:-/work/projects/imas_gpu/nova/jax-cache/nova-prewarm}"
  else
    fill_root "$1"
  fi
}

# (a) The fill: one cold compile per arm into a root created empty here, so the
# arm's own first call is the compile that writes the entry the load reads.
export NOVA_CACHE_PREWARM_RUN=1
export NOVA_CACHE_MISS_BUDGET=0
for cells in ${CELLS}; do
  root="$(fill_root "${cells}")"
  mkdir -p -- "${root}"
  export NOVA_COMPILATION_CACHE_ROOT="${root}"
  run_log "${OUT}/fill-${cells}.log" "${PYTHON}" "${DRIVER}" fill \
    --cells "${cells}" --receipt "${OUT}/fill/${cells}.json" --role fill
  code=$?
  printf 'FILL_STATUS_%s=%s\n' "${cells}" "${code}"
  if [[ "${code}" -ne 0 ]]; then
    status=1
  fi
  if grep -q 'Error writing persistent compilation cache entry' \
    "${OUT}/fill-${cells}.log"; then
    printf 'FILL_PERSISTED_%s=no\n' "${cells}"
    status=1
  else
    printf 'FILL_PERSISTED_%s=yes\n' "${cells}"
  fi
done
unset NOVA_CACHE_PREWARM_RUN

# (b) The load: one fresh process per arm against the filled root, miss budget
# zero. The first call, executable size and peak host memory are what the
# clause bounds.
export NOVA_CACHE_MISS_BUDGET=0
for cells in ${CELLS}; do
  export NOVA_COMPILATION_CACHE_ROOT="$(warm_root "${cells}")"
  run_log "${OUT}/load-${cells}.log" "${PYTHON}" "${DRIVER}" load \
    --cells "${cells}" --receipt "${OUT}/load/${cells}.json" --role load
  code=$?
  printf 'LOAD_STATUS_%s=%s\n' "${cells}" "${code}"
  if [[ "${code}" -ne 0 ]]; then
    status=1
  fi
done

# (c) The receipt check: a load that met the clause records no miss and stays
# inside each bound, and the check names the receipt that did not.
load_receipts=()
for cells in ${CELLS}; do
  load_receipts+=("--receipt" "${OUT}/load/${cells}.json")
done
run_log "${OUT}/load-receipt-check.log" "${PYTHON}" "${DRIVER}" check \
  "${load_receipts[@]}"
code=$?
printf 'LOAD_RECEIPT_CHECK_STATUS=%s\n' "${code}"
if [[ "${code}" -ne 0 ]]; then
  status=1
fi

# (d) The control: an empty cache root must record a miss, exceed the miss
# budget and exit nonzero. The check over those receipts is the load clause
# applied to them, and it must fail.
export NOVA_CACHE_MISS_BUDGET=0
for cells in ${CELLS}; do
  export NOVA_COMPILATION_CACHE_ROOT="${JOB_DIR}/control/${cells}"
  mkdir -p -- "${NOVA_COMPILATION_CACHE_ROOT}"
  run_log "${OUT}/control-${cells}.log" "${PYTHON}" "${DRIVER}" control \
    --cells "${cells}" --receipt "${OUT}/control/${cells}.json" --role control
  code=$?
  printf 'CONTROL_STATUS_%s=%s\n' "${cells}" "${code}"
  if [[ "${code}" -eq 0 ]]; then
    printf 'CONTROL_EXIT_ZERO_%s=the guard did not refuse an empty cache\n' "${cells}"
    status=1
  fi
done

control_receipts=()
for cells in ${CELLS}; do
  control_receipts+=("--receipt" "${OUT}/control/${cells}.json")
done
run_log "${OUT}/control-receipt-check.log" "${PYTHON}" "${DRIVER}" check \
  "${control_receipts[@]}"
code=$?
printf 'CONTROL_RECEIPT_CHECK_STATUS=%s\n' "${code}"
if [[ "${code}" -eq 0 ]]; then
  printf 'CONTROL_RECEIPT_CHECK_PERSISTED=the guard is inert on an empty cache\n'
  status=1
fi

# (e) The whole test file with the cache enabled, in one fresh process. The
# seven read ids share one module-scoped prerequisite fixture, and that fixture
# fails unless its own compile child records zero misses, so this arm is where
# their own assertions carry the clause. The cold-compile record ids run here
# too: they disable the cache themselves, hold their own bound, and write their
# receipts into the kept directory named below.
export NOVA_COMPILATION_CACHE_ROOT="$(warm_root 132)"
export NOVA_TOPOLOGY_EVIDENCE_DIR="${OUT}/cold-receipts"
mkdir -p -- "${NOVA_TOPOLOGY_EVIDENCE_DIR}"
run_log "${OUT}/whole-file.log" "${PYTHON}" -m pytest -p no:cacheprovider -q \
  "${REPO}/tests/equilibrium/test_topology_read.py"
code=$?
printf 'WHOLE_FILE_STATUS=%s\n' "${code}"
printf 'WHOLE_FILE_SUMMARY=%s\n' \
  "$(grep -E '[0-9]+ (passed|failed|error)' "${OUT}/whole-file.log" | tail -1)"
if [[ "${code}" -ne 0 ]]; then
  status=1
fi
printf 'COLD_RECEIPTS_DIR=%s\n' "${NOVA_TOPOLOGY_EVIDENCE_DIR}"
ls -1 -- "${NOVA_TOPOLOGY_EVIDENCE_DIR}" 2>/dev/null | head -20

printf 'JOB_EXIT=%s\n' "${status}"
printf 'EXIT=%s\n' "${status}"
exit "${status}"