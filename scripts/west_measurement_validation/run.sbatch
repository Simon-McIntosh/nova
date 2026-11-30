#!/usr/bin/env bash
# Resource requests are passed on the submitting command line, not declared
# here, so the same body serves the H200 rung and the CPU fallback.
#   sbatch --partition=betelgeuse --reservation=gpu_0003_grpA --gres=gpu:1 \
#     --cpus-per-task=4 --mem=200G --time=02:00:00 \
#     scripts/west_measurement_validation/run.sbatch <repo> <out> uniform-0.04
set -euo pipefail
repo="$1"
out="$2"
mesh="$3"
shift 3
export TMPDIR=/tmp
export PYTHONPATH="$repo"
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [ -z "${SLURM_JOB_ACCOUNT:-}" ]; then
  echo "no allocation" >&2
fi
if env | grep -q '^SLURMD_NODENAME='; then
  if [ -c /dev/nvidia0 ]; then
    export JAX_PLATFORMS=cuda,cpu
  else
    export JAX_PLATFORMS=cpu
  fi
fi
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
mkdir -p "$out"
printf '# revision: %s tree: %s\n' "$(git -C "$repo" rev-parse HEAD)" "$repo"
printf '# command: bash scripts/west_measurement_validation/run.sbatch %q %q %q' \
  "$repo" "$out" "$mesh"
printf ' %q' "$@"
printf '\n'
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv || true
set +e
/home/ITER/mcintos/Code/nova/.venv/bin/python -u \
  "$repo/scripts/west_measurement_validation/measure.py" \
  --output "$out" --mesh "$mesh" "$@"
code=$?
set -e
printf 'EXIT=%s\n' "$code"
exit "$code"