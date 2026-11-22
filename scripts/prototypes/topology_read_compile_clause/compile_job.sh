#!/usr/bin/env bash
#
# Compile the kernel-backed topology read at each named cell count and report
# the device buffers the compiled program asks for. Nothing is executed, so a
# program that cannot fit on the device still reports what it requested.
#
# usage: compile_job.sh OUTPUT_DIRECTORY
#
# `NOVA_READ_CELLS` narrows the arms compiled (default `132 300`).
#
# Each arm runs in its own process with its own XLA dump directory under the
# output directory: the textual optimized HLO module and the buffer assignment
# the compiler built from it. The dump is the record of which HLO operation
# owns each allocation, and the module carries that operation's Python source
# metadata.

set -uo pipefail

readonly OUT=${1:?usage: compile_job.sh OUTPUT_DIRECTORY}
readonly HERE="$(dirname "$(realpath -e -- "${BASH_SOURCE[0]}")")"
readonly REPO="$(realpath -e -- "${REPO:-${HERE}/../../..}")"
readonly LANE="${REPO}/scripts/h200_test_lane"
readonly DRIVER="${HERE}/measure.py"
readonly PYTHON=/home/ITER/mcintos/Code/nova/.venv/bin/python
readonly REVISION="$(git -C "${REPO}" rev-parse HEAD)"
readonly CELLS="${NOVA_READ_CELLS:-132 300}"
readonly XLA_EXTRA="${NOVA_XLA_EXTRA_FLAGS:-}"

JOB_DIR="$(mktemp -d "/tmp/topology-read-buffers-${SLURM_JOB_ID:-$$}-XXXXXX")" || {
  printf 'SCRATCH_FAILED\nEXIT=2\n'
  exit 2
}
trap 'rm -rf -- "${JOB_DIR}"' EXIT

mkdir -p -- "${OUT}/compile" "${OUT}/buffers"

export TMPDIR=/tmp
export PYTHONPATH="${REPO}:${LANE}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda,cpu}"
export JAX_ENABLE_COMPILATION_CACHE=0
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none

printf 'JOB_ID=%s\n' "${SLURM_JOB_ID:-local}"
printf 'NODE=%s\n' "$(hostname)"
printf 'PARTITION=%s\n' "${SLURM_JOB_PARTITION:-unknown}"
printf 'FreeMem=%s kB\n' "$(awk '/MemFree|MemAvailable/ {print $2}' /proc/meminfo | tr '\n' ' ')"
printf 'REVISION=%s\n' "${REVISION}"
printf 'TREE=%s\n' "${REPO}"
printf 'OUT=%s\n' "${OUT}"
printf 'SCRATCH=%s\n' "${JOB_DIR}"
"${PYTHON}" -c 'import jax; print("DEVICES=%s" % [d.device_kind for d in jax.devices()])' 2>&1 | tail -1
printf '\n'

status=0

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

for cells in ${CELLS}; do
  dump="${OUT}/dump-${cells}"
  export XLA_DUMP_DIR="${dump}"
  export XLA_FLAGS="--xla_dump_to=${dump} --xla_dump_hlo_as_text --xla_dump_buffer_assignment_analysis --xla_dump_hlo_pass_re=after_optimizations ${XLA_EXTRA}"
  run_log "${OUT}/compile-${cells}.log" "${PYTHON}" "${DRIVER}" compile \
    --cells "${cells}" --receipt "${OUT}/compile/${cells}.json"
  code=$?
  printf 'COMPILE_STATUS_%s=%s\n' "${cells}" "${code}"
  [[ "${code}" -ne 0 ]] && status=1
  grep -m1 'hlo_rematerialization' "${OUT}/compile-${cells}.log" \
    && printf 'REMEMAT_%s=yes\n' "${cells}" || printf 'REMEMAT_%s=none\n' "${cells}"
  printf 'DUMP_FILES_%s=\n' "${cells}"
  find "${dump}" -maxdepth 1 -type f -printf '%f %s\n' 2>/dev/null | sort | head -40
  run_log "${OUT}/buffers-${cells}.log" "${PYTHON}" "${DRIVER}" buffers \
    --dump "${dump}" --top 10 --receipt "${OUT}/buffers/${cells}.json"
  code=$?
  printf 'BUFFERS_STATUS_%s=%s\n' "${cells}" "${code}"
  [[ "${code}" -ne 0 ]] && status=1
  grep -E 'BUFFER_TOTALS|BUFFER_LARGEST' "${OUT}/buffers-${cells}.log" || true
done

unset XLA_FLAGS

printf 'JOB_EXIT=%s\n' "${status}"
printf 'EXIT=%s\n' "${status}"
exit "${status}"