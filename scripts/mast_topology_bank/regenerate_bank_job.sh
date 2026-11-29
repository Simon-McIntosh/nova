#!/bin/bash
# Regenerate the twelve-arm MAST topology bank from the committed driver.
#
# Run this as a scheduler payload: either as an sbatch script file, or as the
# payload of srun/sbatch --wrap.  It never calls uv, because the compute-node
# wrapper injects --no-sync and a payload that also passes it dies before
# Python starts.
#
#   sbatch --partition=betelgeuse --reservation=gpu_0003_grpA --gres=gpu:1 \
#     --cpus-per-task=4 --mem=64G --time=02:00:00 --job-name=mast-bank \
#     --output=/absolute/path/mast-bank.log \
#     scripts/mast_topology_bank/regenerate_bank_job.sh <output-dir> <cache-path>
#
# Arguments:
#   OUTPUT_DIR   directory the bank JSON and PNG are written into
#   CACHE_PATH   operand cache the driver checkpoints each shot into
#   DRIVER       bank driver module (default: the committed corroboration driver)
#
# Set JAX_PLATFORMS=cpu for a CPU lane.  Set MAST_BANK_COMPILATION_CACHE_ROOT to
# a writable parent to serve a compilation cache; unset, the drivers use
# $HOME/.cache/nova/jax-compilation.  A root that exists but cannot be written
# stops the driver at configuration, which is how a compile-cache-less run
# announces itself.

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: $0 OUTPUT_DIR CACHE_PATH [DRIVER]" >&2
    exit 2
fi
if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "$0: run inside a scheduler allocation, not on a login or fleet node" >&2
    exit 2
fi

# The fleet allocation exports SLURM_JOB_ID too, so its presence does not say
# the caller is on a compute node.  The fleet job runs on the shared
# reservation partition, whose name is reserved rather than a compute lane's,
# and this payload is a multi-hour solve that must never run there.
fleet_partitions=" all login "
if [ "${fleet_partitions#* ${SLURM_JOB_PARTITION:-none} }" != "$fleet_partitions" ]; then
    echo "$0: refusing to run on partition '${SLURM_JOB_PARTITION:-none}' (node $(hostname -s)); submit to a compute partition" >&2
    exit 2
fi

output_dir=$1
cache_path=$2
driver=${3:-}

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [ -z "$driver" ]; then
    driver=$repo_root/docs/figures/primary-xpoint-evidence/efit_topology_corroboration.py
fi

mkdir -p "$output_dir" "$(dirname "$cache_path")"

export TMPDIR=/tmp
export PYTHONPATH=$repo_root
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib-$USER-${SLURM_JOB_ID}}

# The drivers create their cache directory under this root and fail if it is
# absent and unwritable, so it is set only when the caller names a root it can
# write.  Left unset, the drivers use $HOME/.cache/nova/jax-compilation.
if [ -n "${MAST_BANK_COMPILATION_CACHE_ROOT:-}" ]; then
    export NOVA_COMPILATION_CACHE_ROOT=$MAST_BANK_COMPILATION_CACHE_ROOT
fi

echo "regenerate_bank_job: job=$SLURM_JOB_ID node=$(hostname -s) partition=$SLURM_JOB_PARTITION"
echo "regenerate_bank_job: repo=$repo_root"
echo "regenerate_bank_job: driver=$driver"
echo "regenerate_bank_job: output=$output_dir cache=$cache_path"
echo "regenerate_bank_job: JAX_PLATFORMS=${JAX_PLATFORMS:-<default>}"
echo "regenerate_bank_job: NOVA_COMPILATION_CACHE_ROOT=${NOVA_COMPILATION_CACHE_ROOT:-<driver default>}"

status=0
/home/ITER/mcintos/Code/nova/.venv/bin/python \
    "$repo_root/scripts/mast_topology_bank/regenerate_bank.py" \
    --driver "$driver" \
    --output-dir "$output_dir" \
    --cache-path "$cache_path" || status=$?
echo "EXIT=$status"
exit "$status"