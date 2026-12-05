#!/bin/bash
# The topology read's analytic acceptance at the certificate rungs.
#
# Usage: gate.sh <worktree> <logdir>
#
# Runs, in order:
#   1. the four-rung amplitude and position clauses on both analytic states,
#      asserted by measure.py against the design budget;
#   2. the fixed physical-radius order clause on both cases (order >= 1.9);
#   3. the saddle normal-form support order probe (order >= 2.0), the
#      purity/tracing and implicit-tangent ids, and the classification and
#      position-clause head arms;
#   4. the same position ids under NOVA_TOPOLOGY_POSITION_MUTATION=1, which
#      must fail.
# The last line is EXIT=<code>; each step's log carries its own summary and
# every rung's ACCEPTANCE_ROW / ACCEPTANCE_PASS line.
set -u
TREE=${1:?worktree}
LOGS=${2:?log directory}
P=/home/ITER/mcintos/Code/nova/.venv/bin/python
cd "$TREE" || exit 2
export PYTHONPATH="$TREE"
export TMPDIR=${TMPDIR:-/tmp}
export JAX_PLATFORMS=cpu
export MPLCONFIGDIR="$TMPDIR/mpl"
export NOVA_TOPOLOGY_EVIDENCE_DIR="$LOGS/evidence"
mkdir -p "$LOGS/evidence"
status=0

"$P" scripts/prototypes/topology_read_acceptance/measure.py \
  --kind limited --rungs 550,2000,5000,10000 \
  --out "$LOGS/evidence/acceptance-rows.json" \
  > "$LOGS/gate-measure-limited.log" 2>&1 || status=1
"$P" scripts/prototypes/topology_read_acceptance/measure.py \
  --kind diverted --rungs 550,2000,5000,10000 \
  --out "$LOGS/evidence/acceptance-rows.json" \
  > "$LOGS/gate-measure-diverted.log" 2>&1 || status=1

timeout 1500 "$P" -m pytest -p no:cacheprovider -p no:timeout -q -s -o addopts="" \
  "tests/equilibrium/test_topology_read.py::test_saddle_support_order[limited]" \
  > "$LOGS/gate-order-limited.log" 2>&1 || status=1
timeout 1500 "$P" -m pytest -p no:cacheprovider -p no:timeout -q -s -o addopts="" \
  "tests/equilibrium/test_topology_read.py::test_saddle_support_order[diverted]" \
  > "$LOGS/gate-order-diverted.log" 2>&1 || status=1

timeout 400 "$P" -m pytest -p no:cacheprovider -q -s -o addopts="" \
  "tests/equilibrium/test_topology_read.py::test_saddle_curved_support_order" \
  "tests/equilibrium/test_topology_read.py::test_stationary_position_implicit_tangent" \
  "tests/equilibrium/test_topology_read.py::test_topology_read_traces" \
  "tests/equilibrium/test_topology_read.py::test_closed_form_carrier_read[limited]" \
  "tests/equilibrium/test_topology_read.py::test_closed_form_carrier_read[diverted]" \
  "tests/equilibrium/test_topology_read.py::test_topology_shift_fails_position_clause[limited]" \
  "tests/equilibrium/test_topology_read.py::test_topology_shift_fails_position_clause[diverted]" \
  > "$LOGS/gate-properties.log" 2>&1 || status=1

NOVA_TOPOLOGY_POSITION_MUTATION=1 timeout 400 "$P" -m pytest \
  -p no:cacheprovider -q -o addopts="" \
  "tests/equilibrium/test_topology_read.py::test_topology_shift_fails_position_clause[limited]" \
  "tests/equilibrium/test_topology_read.py::test_topology_shift_fails_position_clause[diverted]" \
  > "$LOGS/gate-negative-control.log" 2>&1
mutation=$?
if [ "$mutation" != "1" ]; then
  echo "NEGATIVE CONTROL EXIT WAS $mutation, EXPECTED 1" >> "$LOGS/gate-negative-control.log"
  status=1
fi
echo "EXIT=$status"