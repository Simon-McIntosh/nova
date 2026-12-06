#!/bin/bash
# Runs this node's own gates — the seam gate, the description-identity gate and
# the census contracts — and writes a log whose header names the revision, the
# tree, the command and the module each gate imported, and whose last line is a
# bare EXIT=<code>.  Relative paths are used so the log carries no worktree path.
set -u
WT=${WT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
NODE_DIR=$(dirname "$(realpath "$0")")
LOG="$NODE_DIR/receipts/gates.log"
PY=${PY:-/home/ITER/mcintos/Code/nova/.venv/bin/python}
export JAX_PLATFORMS=cpu
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl
cd "$WT" || exit 90
{
  echo "# revision: $(git rev-parse HEAD)"
  echo "# worktree: $(basename "$WT")"
  echo "# command: PYTHONPATH=. :packages/nova-ingest $PY -m pytest -p no:cacheprovider -q packages/nova-ingest/tests/test_mast_seam.py packages/nova-ingest/tests/test_mast_description_identity.py tests/test_imas_seam_census.py"
  echo "# cwd: worktree root"
  PYTHONPATH="$PWD:$PWD/packages/nova-ingest" "$PY" -c \
    "import os, nova_ingest.mast_description as m; print('# module: ' + os.path.relpath(m.__file__, os.getcwd()))"
  PYTHONPATH="$PWD:$PWD/packages/nova-ingest" "$PY" -m pytest -p no:cacheprovider -q \
    packages/nova-ingest/tests/test_mast_seam.py \
    packages/nova-ingest/tests/test_mast_description_identity.py \
    tests/test_imas_seam_census.py
  echo "EXIT=$?"
} > "$LOG" 2>&1