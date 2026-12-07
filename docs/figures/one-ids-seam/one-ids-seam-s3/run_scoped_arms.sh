#!/bin/bash
# Two-arm failure-delta measurement over the change's own blast radius.  The
# full suite is 9937 tests per arm and its base arm covered about two percent in
# 37 minutes, so the scope here is stated instead: every test file the change
# touches, plus every test file that names a module the change renames or moves.
# Both arms run the same target list with the same interpreter in one
# allocation, so the two failure sets are comparable and the delta is the number
# that matters.  Each arm also collects the FULL configured suite, which is the
# gate that no test module fails to import after the rename.
set -u
WT=${WT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
NODE_DIR=$(dirname "$(realpath "$0")")
L="$NODE_DIR/receipts"
TARGETS="$NODE_DIR/scoped-targets.txt"
PY=${PY:-/home/ITER/mcintos/Code/nova/.venv/bin/python}
BASE_SHA=${BASE_SHA:-d93c847958a54832b45bb8b16a380662b6d660ff}
D=$(mktemp -d /tmp/$USER-${SLURM_JOB_ID:-$$}-XXXX)
trap 'rm -rf "$D"' EXIT
export TMPDIR="$D"
export JAX_PLATFORMS=cpu
export MPLCONFIGDIR="$D/mpl"
mkdir -p "$L"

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
  local present=() path
  while read -r path; do
    [ -e "$root/$path" ] && present+=("$path")
  done < "$TARGETS"
  (
    cd "$root" || exit 90
    PYTHONPATH="$root:$root/packages/nova-ingest" "$PY" -m pytest \
      -p no:cacheprovider -q --collect-only > "$L/$tag-collect.log" 2>&1
    echo "$tag collect exit=$?" >> "$L/summary.txt"
    PYTHONPATH="$root:$root/packages/nova-ingest" "$PY" -m pytest \
      -p no:cacheprovider -q --basetemp="$D/bt-$tag" "${present[@]}" \
      > "$L/$tag-scoped.log" 2>&1
    status=$?
    echo "$tag scoped exit=$status targets=${#present[@]}" >> "$L/summary.txt"
    grep -E '^(FAILED|ERROR) ' "$L/$tag-scoped.log" | sed 's/ - .*//' | sort \
      > "$L/$tag-scoped-failures.txt"
  )
}

: > "$L/summary.txt"
date -Is >> "$L/summary.txt"
echo "base_sha=$BASE_SHA head=$(git -C "$WT" rev-parse HEAD) targets=$(wc -l < "$TARGETS")" \
  >> "$L/summary.txt"
run base "$D/base"
run head "$WT"
date -Is >> "$L/summary.txt"
for f in "$L"/base-collect.log "$L"/head-collect.log \
         "$L"/base-scoped.log "$L"/head-scoped.log; do
  echo "== $(basename "$f")" >> "$L/summary.txt"
  tail -2 "$f" >> "$L/summary.txt"
done
echo "== failures added at head" >> "$L/summary.txt"
comm -13 "$L/base-scoped-failures.txt" "$L/head-scoped-failures.txt" >> "$L/summary.txt"
echo "== failures cleared at head" >> "$L/summary.txt"
comm -23 "$L/base-scoped-failures.txt" "$L/head-scoped-failures.txt" >> "$L/summary.txt"