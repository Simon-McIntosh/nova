#!/bin/bash
# Solve one graded WEST mesh from its assembled operator by the in-place
# Cholesky route and report the midplane probes.
#
# usage: sbatch scripts/west_iron_linear/solve_graded.sh <tree> <revision> <blob> <mesh> <operator-dir> <reference-receipt>
set -u
tree=$1
revision=$2
blob=$3
mesh=$4
out=$5
reference=$6
python=/home/ITER/mcintos/Code/nova/.venv/bin/python
logs=$tree/.reassembly/logs

mkdir -p "$out" && mkdir -p "$logs" || exit 3
export TMPDIR=/tmp
export PYTHONPATH="$tree"
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export XLA_FLAGS=--xla_gpu_autotune_level=0
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export NOVA_COMPILATION_CACHE_ROOT=$tree/.reassembly/jax-cache
export MPLCONFIGDIR=$tree/.reassembly/matplotlib
mkdir -p "$NOVA_COMPILATION_CACHE_ROOT" "$MPLCONFIGDIR"

cd "$tree" || exit 4
echo "# tree $tree"
echo "# revision $(git rev-parse HEAD)"
echo "# cwd $(pwd -P)"
echo "# mesh $mesh"
echo "# python $("$python" -c 'import sys; print(sys.version)' 2>&1)"
echo "# imported $("$python" -c 'import nova.biot.magnetisation as m; print(m.__file__)')"

if [ ! -e "$out/graded-16-80-cholesky.json" ]; then
    cp "$reference" "$out/graded-16-80-cholesky.json" || exit 5
fi

if [ -e "$out/$mesh-cholesky.json" ]; then
    echo "solve skipped: $out/$mesh-cholesky.json is present"
else
    "$python" scripts/west_iron_linear/measure.py \
        --revision "$revision" --blob "$blob" --output "$out" --mesh "$mesh" \
        --refinement --resume-refinement --cholesky > "$logs/solve-$mesh.log" 2>&1
    code=$?
    echo "solve EXIT=$code"
    tail -n 30 "$logs/solve-$mesh.log"
    if [ "$code" -ne 0 ]; then
        exit "$code"
    fi
fi
echo "EXIT=0"