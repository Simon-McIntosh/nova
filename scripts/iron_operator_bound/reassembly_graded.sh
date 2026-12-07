#!/bin/bash
# Assemble one graded WEST mesh under the near-pair rule and certify the
# largest metric-weighted quotient of the operator it builds.
#
# usage: sbatch scripts/iron_operator_bound/reassembly_graded.sh <tree> <revision> <blob> <mesh> <stage>
#   <tree>      worktree to run from, already holding <revision>
#   <revision>  revision the assembly is stamped with
#   <blob>      git blob of scripts/west_iron_linear/measure.py at it
#   <mesh>      graded mesh label, such as graded-8-40
#   <stage>     assemble | certify | all
set -u
tree=$1
revision=$2
blob=$3
mesh=$4
stage=$5
python=/home/ITER/mcintos/Code/nova/.venv/bin/python
root=$tree/.reassembly
new=$root/operator
out=$root/reassembled
logs=$root/logs

mkdir -p "$new" "$out/probe" "$out/certify" "$logs" || exit 3
probe=$root/writable-probe
: > "$probe" || { echo "# $root is not writable"; exit 3; }
rm -f "$probe"

export TMPDIR=/tmp
export PYTHONPATH="$tree"
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export XLA_FLAGS=--xla_gpu_autotune_level=0
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export NOVA_COMPILATION_CACHE_ROOT=$root/jax-cache
export MPLCONFIGDIR=$root/matplotlib
mkdir -p "$NOVA_COMPILATION_CACHE_ROOT" "$MPLCONFIGDIR"

cd "$tree" || exit 4
echo "# tree $tree"
echo "# revision $(git rev-parse HEAD)"
echo "# cwd $(pwd -P)"
echo "# mesh $mesh"
echo "# stage $stage"
echo "# python $("$python" -V 2>&1)"
"$python" -c 'import nova.biot.magnetisation as m; print("# imported", m.__file__)'

step() {
    name=$1
    shift
    "$python" "$@" > "$logs/$name.log" 2>&1
    code=$?
    echo "$name EXIT=$code"
    if [ "$code" -ne 0 ]; then
        tail -n 40 "$logs/$name.log"
        exit "$code"
    fi
}

held() {
    if [ -e "$1" ]; then
        echo "$2 skipped: $1 is present"
        return 0
    fi
    return 1
}

if [ "$stage" != certify ]; then
    held "$out/probe/check.json" check ||
        step check scripts/iron_operator_bound/persisted.py \
            --mode check --output "$out/probe"
    held "$new/$mesh.json" assemble ||
        step assemble scripts/west_iron_linear/measure.py --mesh "$mesh" \
            --assemble-only --refinement --revision "$revision" --blob "$blob" \
            --output "$new"
fi

if [ "$stage" != assemble ]; then
    echo "# certify shift-high ${SHIFT_HIGH:-2.0e-12} bisections ${BISECTIONS:-16}"
    held "$out/certify/certify-$mesh.json" certify ||
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
            step certify scripts/iron_operator_bound/block_quotient.py \
                --mode certify --label "$mesh" --operator "$new/$mesh-operator.npy" \
                --output "$out/certify" --iterations 12 \
                --shift-high "${SHIFT_HIGH:-2.0e-12}" \
                --bisections "${BISECTIONS:-16}"
fi

echo "EXIT=0"