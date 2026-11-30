#!/usr/bin/env bash
#
# One H200 job measuring the production point program against a private cache.
#
# The steps run in the order the load clause needs, each in its own fresh
# process: an empty-cache control that must fail, the fill that compiles the
# program cold, the warm load whose first call and host memory are bounded, the
# identity check between the two processes' rows, and the coarse-tie census test
# against an empty operand store. Every step's output is one log ending in a bare
# `EXIT=<code>` line.
#
# usage: run_job.sh OUTPUT_DIRECTORY
#
# Every cache directory this job creates lives under one job-local directory
# removed by a trap on exit, never under shared storage and never the pinned
# root a lane serves: a removal or rename under shared storage is forbidden
# here, and a private root there was itself the hazard.

set -uo pipefail

readonly OUT=${1:?usage: run_job.sh OUTPUT_DIRECTORY}
readonly HERE="$(dirname "$(realpath -e -- "${BASH_SOURCE[0]}")")"
readonly REPO="$(realpath -e -- "${HERE}/../../..")"
readonly LANE="${REPO}/scripts/h200_test_lane"
readonly DRIVER="${HERE}/measure.py"
readonly PYTHON=/home/ITER/mcintos/Code/nova/.venv/bin/python
readonly JOB_DIRECTORY="$(mktemp -d "/tmp/${USER}-${SLURM_JOB_ID:-$$}-XXXX")"
trap 'rm -rf -- "${JOB_DIRECTORY}"' EXIT
readonly CACHE_PARENT="${NOVA_CACHED_POINT_ROOT:-${JOB_DIRECTORY}/cached-point-program}"
readonly SERVED="${CACHE_PARENT}/served"
readonly ORACLE=/home/ITER/mcintos/.local/share/nova/0.11.0
readonly REVISION="$(git -C "${REPO}" rev-parse HEAD)"
readonly ARMS="${NOVA_CACHED_POINT_ARMS:-row-132 census-250 census-500 census-2132}"

# The shared project store is neither written to nor removed from: other lanes
# keep their receipts there, and a removal destroys work this repository cannot
# reconstruct. The job reads nothing from it and writes nothing there -- its
# receipts go to the caller's output directory, which may itself be shared, but
# every cache directory and the operand store live under one job-local
# directory in /tmp removed by the trap above. Refuse rather than recreate the
# hazard. SHARED_ROOT exists so the refusal can be exercised against a
# throwaway directory instead of the real store.
readonly SHARED_ROOT="${NOVA_CACHED_POINT_SHARED_ROOT:-/work}"
for path in "${OUT}" "${CACHE_PARENT}"; do
  resolved="$(realpath -m -- "${path}")"
  case "${resolved}" in
    "${SHARED_ROOT}"|"${SHARED_ROOT}"/*)
      printf 'error: %s resolves to %s, under the shared project store; this job writes and removes nothing there\n' \
        "${path}" "${resolved}" >&2
      exit 2
      ;;
  esac
done

mkdir -p -- "${OUT}/control" "${OUT}/cold" "${OUT}/warm" "${OUT}/identity" \
  "${SERVED}"

export TMPDIR=/tmp
export PYTHONPATH="${REPO}:${LANE}"
export NOVA_ANALYTIC_ORACLE_CACHE="${ORACLE}"
export NOVA_CACHED_POINT_MACHINE_CACHE="${ORACLE}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu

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
printf 'OUT=%s\n' "${OUT}"
printf 'JOB_DIRECTORY=%s\n' "${JOB_DIRECTORY}"
printf 'CACHE_PARENT=%s\n' "${CACHE_PARENT}"
"${PYTHON}" -c 'import jax; print("DEVICES=%s" % [d.device_kind for d in jax.devices()])' 2>&1 | tail -1
printf '\n'

status=0

# (a) The control: an empty cache root must record misses and exit nonzero, so a
# cold start cannot pass for a warm load. Each arm gets its own never-reused
# directory under the job-local parent, so the first compile is a miss without
# any removal.
for arm in ${ARMS}; do
  export NOVA_COMPILATION_CACHE_ROOT="${CACHE_PARENT}/control-${arm}"
  mkdir -p -- "${NOVA_COMPILATION_CACHE_ROOT}"
  export NOVA_CACHE_MISS_BUDGET=0
  unset NOVA_CACHE_PREWARM_RUN
  run_log "${OUT}/control-${arm}.log" "${PYTHON}" "${DRIVER}" measure \
    --arm "${arm}" --receipt "${OUT}/control/${arm}.json"
  printf 'CONTROL_STATUS_%s=%s\n' "${arm}" "$?"
done

# (b) The fill: the same programs declared as pre-warm rows, one process each,
# with the pre-warm marker set so the guard leaves the miss budget unenforced.
# Each row also stores its cold-compile rows for the identity check.
export NOVA_COMPILATION_CACHE_ROOT="${SERVED}"
export NOVA_CACHE_MISS_BUDGET=0
export NOVA_CACHE_PREWARM_RUN=1
for arm in ${ARMS}; do
  subset=()
  if [ "${arm}" = census-500 ] || [ "${arm}" = census-2132 ]; then
    subset=(--subset 64)
  fi
  run_log "${OUT}/fill-${arm}.log" "${PYTHON}" "${LANE}/prewarm_row.py" \
    --label "cached-point-${arm}" --receipt "${OUT}/fill.jsonl" -- \
    "${DRIVER}" measure --arm "${arm}" \
    --receipt "${OUT}/cold/${arm}.json" --rows "${OUT}/cold/${arm}.npz" \
    "${subset[@]}"
  code=$?
  printf 'FILL_STATUS_%s=%s\n' "${arm}" "${code}"
  if [ "${code}" -ne 0 ]; then
    status=1
  fi
  # A compile reports its cost whether or not the write reached the disk, so a
  # refused write is named here rather than surfacing as the warm load's miss
  # half an hour later: JAX warns on the failed entry and the row fails with it.
  if grep -q 'Error writing persistent compilation cache entry' \
    "${OUT}/fill-${arm}.log"; then
    printf 'FILL_PERSISTED_%s=no\n' "${arm}"
    status=1
  else
    printf 'FILL_PERSISTED_%s=yes\n' "${arm}"
  fi
done
unset NOVA_CACHE_PREWARM_RUN

# (c) The warm load: one fresh process per arm against the filled root, miss
# budget zero. The receipt's first call and peak host memory are what the load
# clause bounds.
export NOVA_COMPILATION_CACHE_ROOT="${SERVED}"
export NOVA_CACHE_MISS_BUDGET=0
for arm in ${ARMS}; do
  subset=()
  if [ "${arm}" = census-500 ] || [ "${arm}" = census-2132 ]; then
    subset=(--subset 64)
  fi
  run_log "${OUT}/warm-${arm}.log" "${PYTHON}" "${DRIVER}" measure \
    --arm "${arm}" --receipt "${OUT}/warm/${arm}.json" \
    --rows "${OUT}/warm/${arm}.npz" "${subset[@]}"
  code=$?
  printf 'WARM_STATUS_%s=%s\n' "${arm}" "${code}"
  if [ "${code}" -ne 0 ]; then
    status=1
  fi
done

# (d) Identity: cached rows against the cold compile's rows, values and every
# derivative entry compared bit for bit. The 282-cell arm compares every node;
# the 2,132-node arm compares 64 nodes spread over its grid.
for arm in ${ARMS}; do
  run_log "${OUT}/identity-${arm}.log" "${PYTHON}" "${DRIVER}" compare \
    --arm "${arm}" \
    --cold "${OUT}/cold/${arm}.npz" \
    --warm "${OUT}/warm/${arm}.npz" \
    --output "${OUT}/identity/${arm}.json"
  code=$?
  printf 'IDENTITY_STATUS_%s=%s\n' "${arm}" "${code}"
  if [ "${code}" -ne 0 ]; then
    status=1
  fi
done

# (e) The coarse-tie census test against an empty operand store, so the build
# itself runs the point program rather than loading a published operand. It runs
# last: it is the step that can exceed the job's memory limit. It names the warm
# cache directory the 500-cell arm recorded, so a run that measures other arms
# only reports it skipped rather than failing; the census test itself is measured
# by the run that includes that arm.
case " ${ARMS} " in
*" census-500 "*)
  mkdir -p -- "${JOB_DIRECTORY}/operand-store"
  export NOVA_OPERAND_CACHE="${JOB_DIRECTORY}/operand-store"
  export NOVA_ANALYTIC_ORACLE_CACHE="${ORACLE}"
  export NOVA_CACHE_MISS_BUDGET=1000000
  export JAX_COMPILATION_CACHE_DIR="$(
    "${PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1]))["cache_directory"])' "${OUT}/warm/census-500.json"
  )"
  printf 'CENSUS_CACHE_DIRECTORY=%s\n' "${JAX_COMPILATION_CACHE_DIR}"
  readonly TEST_ID="tests/equilibrium/test_topology_read.py::test_census_neighbour_proposals_keep_saddles_across_coarse_ties"
  started=$(date +%s)
  run_log "${OUT}/census-test.log" timeout 900 "${PYTHON}" -m pytest \
    -p no:cacheprovider -p cache_guard -q "${REPO}/${TEST_ID}"
  census_status=$?
  printf 'CENSUS_STATUS=%s\n' "${census_status}"
  printf 'CENSUS_SECONDS=%s\n' "$(( $(date +%s) - started ))"
  if [ "${census_status}" -ne 0 ]; then
    status=1
  fi

  ;;
*)
  printf 'CENSUS_STATUS=skipped:no-census-500-arm\n'
  ;;
esac

printf 'SERVED_ENTRIES=%s\n' "$(
  "${PYTHON}" -c 'import sys, cache_guard; print(cache_guard.program_key_entry_count(sys.argv[1]))' "${JAX_COMPILATION_CACHE_DIR:-${SERVED}}"
)"
printf 'JOB_EXIT=%s\n' "${status}"
printf 'EXIT=%s\n' "${status}"
exit "${status}"
