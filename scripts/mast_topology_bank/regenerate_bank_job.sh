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
#     /absolute/path/to/repo/scripts/mast_topology_bank/regenerate_bank_job.sh \
#     <repo-root> <output-dir> <cache-path>
#
# Arguments:
#   REPO_ROOT    checkout the driver, its modules and its relative inputs are
#                read from.  It is an argument, never inferred from
#                BASH_SOURCE: slurm runs a script payload from its spool copy,
#                so BASH_SOURCE points into /var/spool and names no checkout.
#                The script chdirs here before solving, so every relative path
#                a driver opens (a stored receipt, a bank) resolves inside this
#                checkout rather than in the submitter's directory.
#   OUTPUT_DIR   directory the bank JSON and PNG are written into
#   CACHE_PATH   operand cache the driver checkpoints each shot into
#   DRIVER       bank driver module, absolute or relative to REPO_ROOT
#                (default: the committed corroboration driver)
#
# Set JAX_PLATFORMS=cpu for a CPU lane.  Set MAST_BANK_COMPILATION_CACHE_ROOT to
# a writable parent to serve a compilation cache; unset, the drivers use
# $HOME/.cache/nova/jax-compilation.  A root that exists but cannot be written
# stops the driver at configuration, which is how a compile-cache-less run
# announces itself.

set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "usage: $0 REPO_ROOT OUTPUT_DIR CACHE_PATH [DRIVER]" >&2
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

repo_root=$1
output_dir=$2
cache_path=$3
driver=${4:-}

if [ ! -d "$repo_root" ]; then
    echo "$0: REPO_ROOT '$repo_root' is not a directory" >&2
    exit 2
fi
repo_root=$(cd "$repo_root" && pwd)
if [ -z "$driver" ]; then
    driver=docs/figures/primary-xpoint-evidence/efit_topology_corroboration.py
fi
case "$driver" in
    /*) ;;
    *) driver=$repo_root/$driver ;;
esac
if [ ! -f "$driver" ]; then
    echo "$0: driver '$driver' does not exist" >&2
    exit 2
fi
if [ ! -f "$repo_root/scripts/mast_topology_bank/regenerate_bank.py" ]; then
    echo "$0: '$repo_root' is not a nova checkout (no bank runner)" >&2
    exit 2
fi

# A relative output or cache path names a place in the checkout, not in the
# scheduler's starting directory.
case "$output_dir" in
    /*) ;;
    *) output_dir=$repo_root/$output_dir ;;
esac
case "$cache_path" in
    /*) ;;
    *) cache_path=$repo_root/$cache_path ;;
esac

# Every relative input a driver opens is resolved against the working
# directory, so the solve runs from the checkout the caller named rather than
# from wherever the scheduler started the payload.
cd "$repo_root"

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
echo "regenerate_bank_job: repo=$repo_root cwd=$repo_root"
echo "regenerate_bank_job: revision=$(git -C "$repo_root" rev-parse HEAD 2>/dev/null || echo unknown)"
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