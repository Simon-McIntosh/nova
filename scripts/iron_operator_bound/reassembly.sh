#!/bin/bash
# Reassemble the graded WEST interaction at the near-pair rule and measure the
# demagnetisation bound on it beside the operator it replaces, in one job.
#
# usage: sbatch scripts/iron_operator_bound/reassembly.sh <checkout> <revision> <blob>
#   <checkout>  the worktree to run from; it must already hold <revision>
#   <revision>  the revision the run is stamped with
#   <blob>      the git blob of scripts/west_iron_linear/measure.py at it
#
# The task re-enters the worker fence, so the operator and every receipt land
# inside the checkout under .reassembly/. Shared evidence storage is read-only
# under the fence; the checkout is writable and on the same filesystem, and the
# operator is published from here to the evidence root afterwards. The operator
# the reassembly is compared with is only ever read.
set -u
tree=$1
revision=$2
blob=$3
python=/home/ITER/mcintos/Code/nova/.venv/bin/python
evidence=/work/projects/imas_gpu/nova/evidence/iron-core-magnetisation
prior=$evidence/linear-magnetisation/west-h200
ladder=$prior/graded-16-80-elongated-rule-operator.npy
root=$tree/.reassembly
new=$root/operator
out=$root/reassembled
logs=$root/logs

mkdir -p "$new" "$out/old" "$out/ladder" "$out/new" "$out/probe" "$logs" || exit 3
probe=$root/writable-probe
: > "$probe" || { echo "# $root is not writable"; exit 3; }
rm -f "$probe"

export TMPDIR=/tmp PYTHONPATH="$tree"
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_autotune_level=0 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
# Home is read-only under the worker fence, so every cache a library would keep
# there is redirected into the checkout.
export NOVA_COMPILATION_CACHE_ROOT=$root/jax-cache
export MPLCONFIGDIR=$root/matplotlib
mkdir -p "$NOVA_COMPILATION_CACHE_ROOT" "$MPLCONFIGDIR"

cd "$tree" || exit 4
echo "# tree $tree"
echo "# revision $(git rev-parse HEAD)"
echo "# cwd $(pwd -P)"
echo "# prior $prior"
echo "# new $new"
echo "# out $out"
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

# A job that hit its time limit leaves every finished receipt behind, so each
# step is skipped when its receipt is already present and a resubmission
# continues from where the last one stopped rather than redoing the four-hour
# assembly and the bound solves already on disk.
held() {
    if [ -e "$1" ]; then
        echo "$2 skipped: $1 is present"
        return 0
    fi
    return 1
}

# The instrument reproduces the owner's dense answer on the gate shell before
# any operator is read, so a broken instrument fails here rather than later.
held "$out/probe/check.json" check ||
    step check scripts/iron_operator_bound/persisted.py \
        --mode check --output "$out/probe"

# The reassembly: same mesh, same geometry digest, the near-pair rule at main.
held "$new/graded-16-80-operator.json" assemble ||
    step assemble scripts/west_iron_linear/measure.py --mesh graded-16-80 \
        --assemble-only --revision "$revision" --blob "$blob" --output "$new"

"$python" - "$new" "$prior" "$ladder" "$out" <<'PY'
import json
import sys
from pathlib import Path

new, prior, ladder, out = (Path(argument) for argument in sys.argv[1:])
side = json.loads((new / "graded-16-80-operator.json").read_text())
old = json.loads((prior / "graded-16-80-operator.json").read_text())
ladder_side = json.loads((ladder.with_name(ladder.stem + ".json")).read_text())
row = {
    "reassembled": str(new / "graded-16-80-operator.npy"),
    "prior": str(prior / "graded-16-80-operator.npy"),
    "ladder": str(ladder),
    "reassembled_bytes": (new / "graded-16-80-operator.npy").stat().st_size,
    "prior_bytes": (prior / "graded-16-80-operator.npy").stat().st_size,
    "ladder_bytes": ladder.stat().st_size,
    "reassembled_digest": side["geometry_digest"],
    "prior_digest": old["geometry_digest"],
    "ladder_digest": ladder_side["geometry_digest"],
    "digest_match": side["geometry_digest"] == old["geometry_digest"] == ladder_side["geometry_digest"],
}
(out / "digest-match.json").write_text(json.dumps(row, indent=1) + "\n")
print(json.dumps(row))
assert row["digest_match"], "the reassembly rebuilt a different mesh"
PY
digest_code=$?
echo "digest EXIT=$digest_code"
[ "$digest_code" -eq 0 ] || exit 1

graded=$new/graded-16-80-operator.npy
# The old operator is re-read in this job so both readings share one device and
# one instrument: a moved number is the rule's, not the machine's.
held "$out/old/bound-graded-16-80.json" bound-old ||
    step bound-old scripts/iron_operator_bound/persisted.py \
        --mode bound --label graded-16-80 --output "$out/old"
held "$out/ladder/bound-graded-16-80.json" bound-ladder ||
    step bound-ladder scripts/iron_operator_bound/persisted.py \
        --mode bound --label graded-16-80 --operator "$ladder" --output "$out/ladder"
# The span-scaled operator's largest eigenvalues sit in a cluster of near-equal
# values that a 48-vector restarted basis did not separate in eight hours, so
# the new-operator steps keep an unreduced basis of several hundred directions
# and print the Ritz value, the residual and the iteration count as they go.
# The control and the localisation read the bound's witness rather than solving
# the same operator again.
solve="--size 600 --tolerance 1e-8 --maxiter 600 --every 20"
held "$out/new/bound-graded-16-80.json" bound-new ||
    step bound-new scripts/iron_operator_bound/block_quotient.py \
        --mode bound --label graded-16-80 --operator "$graded" --output "$out/new" $solve
held "$out/new/control-graded-16-80.json" control-new ||
    step control-new scripts/iron_operator_bound/block_quotient.py \
        --mode control --label graded-16-80 --operator "$graded" --output "$out/new" $solve
held "$out/old/localise-graded-16-80.json" localise-old ||
    step localise-old scripts/iron_operator_bound/persisted.py \
        --mode localise --label graded-16-80 --output "$out/old"
held "$out/new/localise-graded-16-80.json" localise-new ||
    step localise-new scripts/iron_operator_bound/block_quotient.py \
        --mode localise --label graded-16-80 --operator "$graded" --output "$out/new" $solve
# The bound is decided exactly by whether mu0 I - Q^{1/2} G Q^{-1/2} is
# positive definite, which a Cholesky factorization settles and a residual
# only approaches: the largest eigenvalues here sit within 1e-7 of the bound,
# so the monitored solve's interval stays open while this certificate closes
# it. Inverse iteration through the factor then reads the largest quotient to
# near machine precision.
#
# The factorization runs on one BLAS thread. At this dimension the threaded
# OpenBLAS path dies with SIGSEGV inside dpotrf, with 31 GB resident against a
# 120 GB request and in a fresh process that never loads the CUDA runtime; on
# one thread the same array factors in 154 s. The assignment covers the
# factorization's own process and leaves the rest of the script multi-threaded.
#
# The operator is expected to fall on the failing side, where a factorization
# at zero is silent about the size of the excess, so the certificate is also
# asked to bisect a positive shift. Its upper end is twice the largest excess
# the 5000-step solve allows, 9.3e-07 of the bound, and each halving refines
# the smallest eigenvalue until the shift is within 1e-17 of it; inverse
# iteration on that factor then returns the quotient above one with its
# residual.
held "$out/new/certify-graded-16-80.json" certify-new ||
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        step certify-new scripts/iron_operator_bound/block_quotient.py \
            --mode certify --label graded-16-80 --operator "$graded" --output "$out/new" \
            --iterations 12 --shift-high 2.0e-12 --bisections 16
printf '# commands\n' > "$logs/commands.txt"
echo "EXIT=0"