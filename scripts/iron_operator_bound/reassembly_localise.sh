#!/bin/bash
# Localise the reassembled bound's witness and report the near pairs it sits on.
#
# The reassembly job read both operators' bounds and the planted control, then
# stopped when this module's localisation read the interaction as if it were a
# state vector.  This runs the four readings that follow the bound, into the
# same receipt directory, so the landed bound and control receipts are not
# rewritten.
#
# usage: sbatch scripts/iron_operator_bound/reassembly_localise.sh <checkout>
set -u
tree=$1
python=/home/ITER/mcintos/Code/nova/.venv/bin/python
prior=/work/projects/imas_gpu/nova/evidence/iron-core-magnetisation/linear-magnetisation/west-h200/graded-16-80-operator.npy
root=$tree/.reassembly
new=$root/operator/graded-16-80-operator.npy
out=$root/reassembled
logs=$root/logs
mkdir -p "$out/old" "$out/new" "$logs" || exit 3

export TMPDIR=/tmp PYTHONPATH="$tree"
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export NOVA_COMPILATION_CACHE_ROOT=$root/jax-cache
export MPLCONFIGDIR=$root/matplotlib
cd "$tree" || exit 4
echo "# tree $tree"
echo "# revision $(git rev-parse HEAD)"
echo "# prior $prior"
echo "# new $new"
echo "# out $out"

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

step localise-old scripts/iron_operator_bound/persisted.py \
    --mode localise --label graded-16-80 --operator "$prior" --output "$out/old"
step localise-new scripts/iron_operator_bound/persisted.py \
    --mode localise --label graded-16-80 --operator "$new" --output "$out/new"
step witness-new scripts/iron_operator_bound/persisted.py \
    --mode witness --label graded-16-80 --operator "$new" --output "$out/new"
step region-new scripts/iron_operator_bound/persisted.py \
    --mode region --label graded-16-80 --operator "$new" --output "$out/new"

echo EXIT=0