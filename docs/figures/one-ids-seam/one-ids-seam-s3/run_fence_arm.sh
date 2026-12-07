#!/bin/bash
# Runs one arm of the armed suite pair with the declared command and the
# declared target list, verbatim, so each arm's command is the template
# resolved over that arm's own tree.
#   ARM=base  revision d93c84795, exported into the job's own temp directory
#             with an alternates-backed git directory, because a few tests read
#             pinned revisions with git show.
#   ARM=head  revision 15672128b, run in the caller's worktree.
set -u
ARM=${ARM:?ARM must be base or head}
WT=${WT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
NODE_DIR=$(dirname "$(realpath "$0")")
L="$NODE_DIR/receipts"
TARGETS="$NODE_DIR/fence-targets.txt"
PY=/home/ITER/mcintos/Code/nova/.venv/bin/python
BASE_SHA=${BASE_SHA:-d93c847958a54832b45bb8b16a380662b6d660ff}
D=$(mktemp -d /tmp/$USER-${SLURM_JOB_ID:-$$}-XXXX)
trap 'rm -rf "$D"' EXIT
export TMPDIR="$D"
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

# TARGET_LIST in the environment replaces the declared list, so a probe can
# measure one named file through the same base export the arms use. A probe
# also sets LOG_TAG so it cannot overwrite an arm's log.
targets=${TARGET_LIST:-$(tr '\n' ' ' < "$TARGETS")}
# deselect-ids.txt carries the same --deselect list into both arms, so a test
# that hangs identically at both revisions is removed identically from both and
# the failure sets stay comparable by name.
deselect=()
if [ -s "$NODE_DIR/deselect-ids.txt" ]; then
  while read -r id || [ -n "$id" ]; do
    case "$id" in ''|'#'*) continue ;; esac
    deselect+=(--deselect "$id")
  done < "$NODE_DIR/deselect-ids.txt"
fi
cd "$root" || exit 90
# The suite pair runs quiet. Only a diagnostic job sets VERBOSE=1, which names
# every test reached in order, so a run that stops early names the id it
# stopped on. The diagnostic is its own job rather than a second pass, so no
# arm pays for both.
if [ "${VERBOSE:-0}" = 1 ]; then
  log="$L/fence-$ARM${LOG_TAG:-}-verbose.log"
  qflag=-v
  suffix="${LOG_TAG:-}-verbose"
  label="$ARM verbose"
else
  log="$L/fence-$ARM${LOG_TAG:-}.log"
  qflag=-q
  suffix="${LOG_TAG:-}"
  label="$ARM"
fi
# PER_FILE=1 runs each target file in its own interpreter, in the declared order,
# with the same deselects and the same per-test timeout. A single interpreter
# compiling every program in the list exhausts the kernel's mapping limit and
# LLVM aborts the process, so grouping by file bounds each process without
# dropping, adding or reordering a test.
{
  echo "# arm: $label"
  echo "# revision: $(git rev-parse HEAD)"
  echo "# command: PYTHONPATH=. JAX_PLATFORMS=cpu $PY -m pytest -p no:cacheprovider $qflag $targets ${deselect[@]+"${deselect[@]}"}"
  echo "# cwd: $(basename "$root")"
  if [ "${PER_FILE:-0}" = 1 ]; then
    echo "# grouping: one interpreter per target file, in the order above"
    rc=0
    n=0
    while read -r file || [ -n "$file" ]; do
      case "$file" in ''|'#'*) continue ;; esac
      n=$((n + 1))
      echo "# file $n: $file"
      PYTHONPATH=. JAX_PLATFORMS=cpu "$PY" -m pytest -p no:cacheprovider "$qflag" "$file" \
        ${deselect[@]+"${deselect[@]}"}
      file_rc=$?
      echo "# file $n exit: $file_rc"
      [ "$file_rc" = 0 ] || rc=1
    done < "$TARGETS"
    echo "EXIT=$rc"
  else
    PYTHONPATH=. JAX_PLATFORMS=cpu "$PY" -m pytest -p no:cacheprovider "$qflag" $targets ${deselect[@]+"${deselect[@]}"}
    echo "EXIT=$?"
  fi
} > "$log" 2>&1
grep -E '^(FAILED|ERROR) ' "$log" | sed 's/ - .*//' | sort \
  > "$L/fence-$ARM$suffix-failures.txt"