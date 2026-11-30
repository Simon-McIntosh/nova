#!/bin/bash
# Reassemble the graded WEST interaction at the near-pair rule and measure the
# demagnetisation bound on it beside the operator it replaces, in one job.
#
# usage: sbatch scripts/iron_operator_bound/reassembly.sh <checkout> <revision> <blob>
#   <checkout>  the worktree to run from; it must already hold <revision>
#   <revision>  the revision the run is stamped with
#   <blob>      the git blob of scripts/west_iron_linear/measure.py at it
#
# The new operator lands in its own directory, so the persisted operator the
# reassembly is compared with is never written to. Every receipt lands under
# the evidence root as the step that produces it finishes.
set -u
tree=$1
revision=$2
blob=$3
python=/home/ITER/mcintos/Code/nova/.venv/bin/python
evidence=/work/projects/imas_gpu/nova/evidence/iron-core-magnetisation
new=$evidence/linear-magnetisation/west-h200/graded-16-80-main
out=$evidence/operator-bound-reassembled
logs=$HOME/.cache/nova-icm-graded-reassembly
mkdir -p "$new" "$out/old" "$out/new" "$out/probe" "$logs"
export TMPDIR=/tmp PYTHONPATH="$tree"
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_autotune_level=0 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cd "$tree" || exit 4
echo "# tree $tree"
echo "# revision $(git rev-parse HEAD)"
echo "# cwd $(pwd -P)"
"$python" -c 'import nova.biot.magnetisation as m, os; print("# imported", m.__file__); print("# resolved", os.getenv("PWD"))'
echo "# python $("$python" -V 2>&1)"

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

# The instrument reproduces the owner's dense answer on the gate shell before
# any operator is read, so a broken instrument fails here rather than later.
step check scripts/iron_operator_bound/persisted.py \
    --mode check --output "$out/probe"

# The reassembly: same mesh, same geometry digest, the near-pair rule at main.
step assemble scripts/west_iron_linear/measure.py --mesh graded-16-80 \
    --assemble-only --revision "$revision" --blob "$blob" --output "$new"

"$python" - "$new" "$evidence/linear-magnetisation/west-h200" "$out" <<'PY'
import json
import sys
from pathlib import Path

new, old, out = map(Path, sys.argv[1:])
side = json.loads((new / "graded-16-80-operator.json").read_text())
prior = json.loads((old / "graded-16-80-operator.json").read_text())
row = dict(
    reassembled=str(new / "graded-16-80-operator.npy"),
    prior=str(old / "graded-16-80-operator.npy"),
    reassembled_bytes=(new / "graded-16-80-operator.npy").stat().st_size,
    prior_bytes=(old / "graded-16-80-operator.npy").stat().st_size,
    reassembled_digest=side["geometry_digest"],
    prior_digest=prior["geometry_digest"],
    digest_match=side["geometry_digest"] == prior["geometry_digest"],
)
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
step bound-old scripts/iron_operator_bound/persisted.py \
    --mode bound --label graded-16-80 --output "$out/old"
step bound-new scripts/iron_operator_bound/persisted.py \
    --mode bound --label graded-16-80 --operator "$graded" --output "$out/new"
step control-new scripts/iron_operator_bound/persisted.py \
    --mode control --label graded-16-80 --operator "$graded" --output "$out/new"
step localise-old scripts/iron_operator_bound/persisted.py \
    --mode localise --label graded-16-80 --output "$out/old"
step localise-new scripts/iron_operator_bound/persisted.py \
    --mode localise --label graded-16-80 --operator "$graded" --output "$out/new"
step witness-new scripts/iron_operator_bound/persisted.py \
    --mode witness --label graded-16-80 --operator "$graded" --output "$out/new"
step region-new scripts/iron_operator_bound/persisted.py \
    --mode region --label graded-16-80 --operator "$graded" --output "$out/new"

echo EXIT=0