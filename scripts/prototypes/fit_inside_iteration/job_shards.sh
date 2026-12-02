#!/bin/bash
# One SLURM job, one worker process per case, each on its own card.
#
# The measured rows of these cases are independent: MAST-U, TCV and ITER 135013
# are separate machines, and the Solov'ev state is a known-answer control. They
# are therefore one measurement sharded across the job's cards rather than one
# card walked in sequence: a single allocation, a receipt per row persisted as
# each lands, so an expiry loses one row rather than the run.
#
# Launched with the shared interpreter directly: uv is never invoked on a
# compute node. The fixture machine is read from the shared persistent store
# (nova.database.filepath.machine_cache_root); NOVA_MACHINE_CACHE_ROOT is left
# unset so the shared store is served rather than an isolated cold build.
#
# Environment (set by the submitter):
#   REPO      worktree root the driver is imported from
#   OUTPUT    directory for the per-case JSON and logs
#   FIGURES   directory the painters write their panels into
#   FIT_DRIVER Python driver in the fit_inside_iteration directory
#   MAX_PASSES, FLUX_TOLERANCE  optional overrides
set -uo pipefail

export TMPDIR=/tmp
REPO="${REPO:?REPO must name the worktree root}"
PYTHON="${PYTHON:-/home/ITER/mcintos/Code/nova/.venv/bin/python}"
OUTPUT="${OUTPUT:?OUTPUT must name the run output directory}"
FIGURES="${FIGURES:?FIGURES must name the figures directory}"
MAX_PASSES="${MAX_PASSES:-500}"
FLUX_TOLERANCE="${FLUX_TOLERANCE:-1.0e-10}"
FIT_DRIVER="${FIT_DRIVER:-run.py}"

export PYTHONPATH="${REPO}"
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH

export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda,cpu}"
export JAX_ENABLE_COMPILATION_CACHE=1
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0

mkdir -p "${OUTPUT}" "${FIGURES}"

# The shared machine-cache store sits under the read-only home a fenced job
# sees, and opening it creates a lock file beside each zarr. Its load path is
# read-only, so a writable root holding symlinks to the shared groups reads
# them warm while its lock files land locally. The store is served, not rebuilt:
# NOVA_MACHINE_CACHE_ROOT points at this mirror, not at an empty directory.
SHARED_CACHE="${SHARED_CACHE:-${HOME}/.local/share/nova/0.11.0}"
# One directory holds everything this job writes to node-local disk, so the
# removal at exit is a single path this script created rather than a pattern
# over a shared /tmp. A reused debug node otherwise accumulates one set of
# mirrors and one compilation cache per shard for every run that lands on it.
CACHE="$(mktemp -d "${TMPDIR}/nova-machine-cache-XXXXXX")"
trap 'rm -rf "${CACHE}"' EXIT
trap 'exit 130' INT TERM
mkdir -p "${CACHE}/nova/0.11.0"
shopt -s nullglob
for entry in "${SHARED_CACHE}"/*.zarr; do
  ln -sfn "${entry}" "${CACHE}/nova/0.11.0/$(basename "${entry}")"
done
shopt -u nullglob
export NOVA_MACHINE_CACHE_ROOT="${CACHE}"
# The Solov'ev certificate resolves its grouped oracle store through XDG user
# data rather than through the machine-cache root, and creates its lock file
# beside the zarr. The store reader reads a dot in a declared directory as a
# path component, so this mirror sits at a dot-free path of its own, holding
# symlinks to the shared groups: the lock lands under the job's writable
# directory and the read follows the link to a warm group.
ORACLE="${CACHE}/oracle"
mkdir -p "${ORACLE}"
shopt -s nullglob
for entry in "${SHARED_CACHE}"/*.zarr; do
  ln -sfn "${entry}" "${ORACLE}/$(basename "${entry}")"
done
shopt -u nullglob
export NOVA_ANALYTIC_ORACLE_CACHE="${ORACLE}"
# The clipped-exterior fixture names no store root of its own and resolves
# through the user data directory, appending the same version directory the
# mirror already holds. Naming the mirror as the user data root gives that
# store the same warm read and the same writable lock path.
export XDG_DATA_HOME="${CACHE}"
export MPLCONFIGDIR="${CACHE}/matplotlib"
mkdir -p "${MPLCONFIGDIR}"
echo "MACHINE_CACHE_ROOT ${CACHE} groups=$(ls -1 "${CACHE}/nova/0.11.0" | wc -l)"

echo "JOB_START $(date -Is) host=$(hostname -s) rev=$(git -C "${REPO}" rev-parse HEAD)"

# one shard per case; iter-stored is the driver's key for the stored ITER case
read -r -a CASES <<< "${CASES:-solovev tcv mastu iter-stored}"
# SLURM exports the allocation's card ids in CUDA_VISIBLE_DEVICES', in the order
# the cards were granted; each shard takes one element so no two share a device
IFS=',' read -r -a CUDA_DEVICES <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
pids=()
for shard in "${!CASES[@]}"; do
  case_name="${CASES[$shard]}"
  # each shard owns one card and two cores, its own compilation cache so the
  # concurrent compiles do not serialise on one directory
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES[$shard]:-$shard}" OMP_NUM_THREADS=2 \
  JAX_COMPILATION_CACHE_DIR="${CACHE}/jax-cache-${shard}" \
    "${PYTHON}" "${REPO}/scripts/prototypes/fit_inside_iteration/${FIT_DRIVER}" \
      --cases "${case_name}" \
      --max-passes "${MAX_PASSES}" \
      --flux-tolerance "${FLUX_TOLERANCE}" \
      --output "${OUTPUT}/${case_name}" \
      --figures "${FIGURES}" \
      > "${OUTPUT}/${case_name}.log" 2>&1 &
  pids+=("$!")
  echo "SHARD_START case=${case_name} card=${shard} pid=$!"
done

status=0
for index in "${!pids[@]}"; do
  if wait "${pids[$index]}"; then
    echo "SHARD_DONE case=${CASES[$index]} exit=0"
  else
    code=$?
    echo "SHARD_DONE case=${CASES[$index]} exit=${code}"
    status=1
  fi
done

echo "JOB_EXIT ${status} $(date -Is)"
exit "${status}"
