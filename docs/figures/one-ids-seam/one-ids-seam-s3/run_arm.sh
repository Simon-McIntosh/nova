#!/bin/bash
# Runs one arm of the two-arm delta over the change's declared blast radius:
# every test file the change touches, plus every test file that names a module
# it renames or moves.  The arms run as separate jobs so each gets the whole
# wall clock; the failure sets are compared afterwards by name, which is why
# the same target list and the same interpreter are used on both sides.
#   ARM=base  exports the base revision into the job's own temp directory and
#             borrows the shared object store through alternates, because a few
#             tests read pinned revisions with git show.
#   ARM=head  runs in the caller's worktree.
set -u
ARM=${ARM:?ARM must be base or head}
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

if [ "$ARM" = base ]; then
  root="$D/base"
  mkdir -p "$root"
  git -C "$WT" archive "$BASE_SHA" | tar -x -C "$root"
  git init -q "$root"
  printf '%s\n' "$(git -C "$WT" rev-parse --path-format=absolute --git-common-dir)/objects" \
    > "$root/.git/objects/info/alternates"
  git -C "$root" update-ref refs/heads/base "$BASE_SHA"
  git -C "$root" symbolic-ref HEAD refs/heads/base
  if ! git -C "$root" cat-file -e "$BASE_SHA:nova/__init__.py"; then
    echo "base arm object store is not readable through alternates" >&2
    exit 89
  fi
else
  root="$WT"
fi

present=()
while read -r path; do
  [ -e "$root/$path" ] && present+=("$path")
done < "$TARGETS"

{
  echo "# arm: $ARM"
  echo "# revision: $(git -C "$root" rev-parse HEAD)"
  echo "# command: $PY -m pytest -p no:cacheprovider -q (targets from scoped-targets.txt)"
  cd "$root" || exit 90
  PYTHONPATH="$root:$root/packages/nova-ingest" "$PY" -c \
    "import os, nova_ingest.mast_description as m; print('# module: ' + os.path.basename(os.path.dirname(m.__file__)) + '/' + os.path.basename(m.__file__))"
  PYTHONPATH="$root:$root/packages/nova-ingest" "$PY" -m pytest \
    -p no:cacheprovider -q --basetemp="$D/bt" "${present[@]}"
  echo "EXIT=$?"
} > "$L/$ARM-scoped.log" 2>&1
grep -E '^(FAILED|ERROR) ' "$L/$ARM-scoped.log" | sed 's/ - .*//' | sort \
  > "$L/$ARM-scoped-failures.txt"