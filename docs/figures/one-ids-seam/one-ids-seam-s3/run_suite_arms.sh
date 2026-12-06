#!/bin/bash
# Two-arm suite measurement on a compute partition: the base revision extracted
# from git, and the working tree at head.  Both arms are run with the same
# interpreter and the same selection, so the two failure sets are comparable and
# the delta is the number that matters.
set -u
WT=${WT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
L="$WT/docs/figures/one-ids-seam/one-ids-seam-s3/receipts"
PY=${PY:-/home/ITER/mcintos/Code/nova/.venv/bin/python}
D=$(mktemp -d /tmp/$USER-${SLURM_JOB_ID:-$$}-XXXX)
BASE_SHA=$(git -C "$WT" rev-parse HEAD)
trap 'rm -rf "$D"' EXIT
export TMPDIR="$D"
export JAX_PLATFORMS=cpu
mkdir -p "$L"

# The base arm is an exported tree plus a git directory that borrows the shared
# object store through alternates, because tests in this arm read pinned
# revisions with `git show` and an exported tree alone cannot answer them.  The
# shared object store is mounted read-only in the fenced environment, and this
# repository's own worktree registration cannot be written, so the arm carries
# its own git directory instead of registering another worktree.
mkdir -p "$D/base"
git -C "$WT" archive "$BASE_SHA" | tar -x -C "$D/base"
git init -q "$D/base"
printf '%s\n' "$(git -C "$WT" rev-parse --path-format=absolute --git-common-dir)/objects" \
  > "$D/base/.git/objects/info/alternates"
git -C "$D/base" update-ref refs/heads/base "$BASE_SHA"
git -C "$D/base" symbolic-ref HEAD refs/heads/base
if ! git -C "$D/base" cat-file -e "$BASE_SHA:nova/__init__.py"; then
  echo "base arm object store is not readable through alternates" >&2
  exit 89
fi

run() {
  local tag="$1" root="$2" status
  (
    cd "$root" || exit 90
    PYTHONPATH="$root:$root/packages/nova-ingest" "$PY" -m pytest \
      -p no:cacheprovider -q --basetemp="$D/bt-$tag" > "$L/$tag-suite.log" 2>&1
  )
  status=$?
  echo "$tag suite exit=$status" >> "$L/summary.txt"
  grep -E '^(FAILED|ERROR) ' "$L/$tag-suite.log" | sed 's/ - .*//' | sort \
    > "$L/$tag-suite-failures.txt"
  (
    cd "$root/packages/nova-ingest" || exit 91
    PYTHONPATH="$root:$root/packages/nova-ingest" "$PY" -m pytest \
      -p no:cacheprovider -q --basetemp="$D/bt-$tag-member" > "$L/$tag-member.log" 2>&1
  )
  status=$?
  echo "$tag member exit=$status" >> "$L/summary.txt"
  grep -E '^(FAILED|ERROR) ' "$L/$tag-member.log" | sed 's/ - .*//' | sort \
    > "$L/$tag-member-failures.txt"
}

: > "$L/summary.txt"
date -Is >> "$L/summary.txt"
echo "base_sha=$BASE_SHA head=$(git -C "$WT" rev-parse HEAD)" >> "$L/summary.txt"
run base "$D/base"
run head "$WT"
date -Is >> "$L/summary.txt"
for f in "$L"/base-suite.log "$L"/head-suite.log "$L"/base-member.log "$L"/head-member.log; do
  echo "== $(basename "$f")" >> "$L/summary.txt"
  tail -2 "$f" >> "$L/summary.txt"
done
for name in suite member; do
  echo "== $name failures added at head" >> "$L/summary.txt"
  comm -13 "$L/base-$name-failures.txt" "$L/head-$name-failures.txt" >> "$L/summary.txt"
  echo "== $name failures cleared at head" >> "$L/summary.txt"
  comm -23 "$L/base-$name-failures.txt" "$L/head-$name-failures.txt" >> "$L/summary.txt"
done