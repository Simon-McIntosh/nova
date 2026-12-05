#!/usr/bin/env bash
# Compile the canonical solve programs into the pinned shared cache.
#
# The pinned root is on shared storage and outside every pruner root: not under
# $HOME/.cache, and not inside a worktree, so a pre-warm survives until the next
# merge-time pre-warm replaces it. Naming that root is not enough to fill it:
# only some drivers configure the persistent cache themselves, and
# JAX_ENABLE_COMPILATION_CACHE on its own leaves the cache directory unset, in
# which state every compile is recorded as a miss and written nowhere. The
# payload therefore resolves the runtime directory through
# default_persistent_compilation_cache_root() and exports it as
# JAX_COMPILATION_CACHE_DIR, which is what makes each row's compilations land.
#
# This run declares itself a pre-warm, so the cache guard records its misses and
# leaves the budget unenforced: filling the cache is what the job is for.
#
# ONE job per pre-warm: each distinct program runs in its own process because
# an interpreter retains every executable it compiles.

set -euo pipefail

readonly PYTHON=/home/ITER/mcintos/Code/nova/.venv/bin/python
# Inside the batch job the shell runs a spooled copy of this file, so the
# script path there is not the lane directory; the submitter passes it.
readonly LANE_DIRECTORY="${NOVA_PREWARM_LANE_DIRECTORY:-$(dirname "$(realpath -e -- "${BASH_SOURCE[0]}")")}"
readonly DEFAULT_PINNED_ROOT=/work/projects/imas_gpu/nova/jax-cache/nova-prewarm

usage() {
  printf '%s\n' \
    'usage: scripts/h200_test_lane/prewarm.sh --log PATH [--wait] [--dry-run]' \
    '' \
    'Submit one H200 job that compiles the canonical programs into the pinned cache.' \
    '  --log PATH  capture stdout and stderr in this caller-selected file' \
    '  --wait      remain in the foreground and return the batch job status' \
    '  --dry-run   print the resolved submission without calling sbatch'
}

run_payload() {
  shift

  readonly repository_root="${NOVA_PREWARM_REPOSITORY_ROOT:?missing repository root}"
  readonly expected_revision="${NOVA_PREWARM_EXPECTED_REVISION:?missing expected revision}"
  readonly actual_revision="$(git -C "${repository_root}" rev-parse HEAD)"
  readonly pinned_root="${NOVA_COMPILATION_CACHE_ROOT:-${DEFAULT_PINNED_ROOT}}"
  readonly receipt_directory="${pinned_root}/receipts"
  readonly receipt="${receipt_directory}/prewarm-${actual_revision:0:12}-${SLURM_JOB_ID:-local}.jsonl"
  readonly pin="${pinned_root}/prewarm-latest.json"
  export TMPDIR=/tmp
  output_directory="$(mktemp -d "${TMPDIR}/nova-prewarm-${SLURM_JOB_ID:-local}-XXXX")"
  trap 'rm -rf -- "${output_directory}"' EXIT

  mkdir -p "${receipt_directory}" "${output_directory}"

  export NOVA_COMPILATION_CACHE_ROOT="${pinned_root}"
  export NOVA_CACHE_PREWARM_RUN=1
  export NOVA_ANALYTIC_ORACLE_CACHE="${output_directory}/oracle"
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export PYTHONPATH="${repository_root}:${LANE_DIRECTORY}"
  export JAX_PLATFORMS=cuda,cpu
  export JAX_ENABLE_COMPILATION_CACHE=1
  export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
  export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0

  # JAX_ENABLE_COMPILATION_CACHE alone enables nothing: it leaves
  # jax_compilation_cache_dir unset, and a compile then reports a miss it never
  # persists. The directory is resolved through nova's own runtime identity here
  # and exported, so every row inherits a configured persistent cache whatever
  # its drivers do with their own configuration.
  local served_directory
  if ! served_directory="$(
    "${PYTHON}" -c 'from nova.jax.config import default_persistent_compilation_cache_root as resolve_root, configure_persistent_compilation_cache as configure; print(configure(resolve_root()).directory)'
  )"; then
    printf 'PREWARM_DIRECTORY_UNRESOLVED\n'
    printf 'PREWARM_EXIT_STATUS=1\n'
    return 1
  fi
  export JAX_COMPILATION_CACHE_DIR="${served_directory}"
  printf 'PREWARM_SERVED_DIRECTORY=%s\n' "${served_directory}"

  printf 'PREWARM_START=%(%Y-%m-%dT%H:%M:%S%z)T\n' -1
  printf 'SLURM_JOB_ID=%s\n' "${SLURM_JOB_ID:-unknown}"
  printf 'SLURM_JOB_NODELIST=%s\n' "${SLURM_JOB_NODELIST:-unknown}"
  printf 'SLURM_JOB_PARTITION=%s\n' "${SLURM_JOB_PARTITION:-unknown}"
  printf 'SOURCE_REVISION=%s\n' "${actual_revision}"
  printf 'PREWARM_PINNED_ROOT=%s\n' "${pinned_root}"
  printf 'NOVA_COMPILATION_CACHE_ROOT=%s\n' "${NOVA_COMPILATION_CACHE_ROOT}"
  printf 'NOVA_CACHE_PREWARM_RUN=%s\n' "${NOVA_CACHE_PREWARM_RUN}"
  printf 'PREWARM_RECEIPT=%s\n' "${receipt}"
  printf 'TMPDIR=%s\n' "${TMPDIR}"

  if [[ "${actual_revision}" != "${expected_revision}" ]]; then
    printf 'SOURCE_REVISION_MISMATCH expected=%s actual=%s\n' \
      "${expected_revision}" "${actual_revision}"
    printf 'PREWARM_EXIT_STATUS=42\n'
    return 42
  fi

  local status=0
  compile_row() {
    local label=$1
    local extra=()
    shift
    if [[ "${1:-}" == '--allow-pytest-failures' ]]; then
      extra+=("$1")
      shift
    fi
    printf 'PREWARM_PROGRAM_START=%s\n' "${label}"
    "${PYTHON}" "${LANE_DIRECTORY}/prewarm_row.py" --label "${label}" \
      "${extra[@]}" --receipt "${receipt}" -- "$@" || status=$?
  }

  # The fixture-floor command already loops over all four certificate cases.
  # Passing --case to it does not select one row, so repeating it recompiles
  # the same workload four times. Keep its figures and fixture store local.
  compile_row solve-fixture-floor \
    "${LANE_DIRECTORY}/prewarm_rows.py" fixture-floor "${output_directory}"
  # A numerical assertion can fail after every executable has been persisted.
  # Keep its command status in the receipt without withholding the cache pin.
  compile_row forward-compile-identity --allow-pytest-failures pytest \
    "${repository_root}/tests/test_forward_compile_identity.py" \
    -p no:cacheprovider -p cache_guard
  # The lane's own target. A cache key carries the jitted function's abstract
  # shapes, so the certificate rows above compile a different key set from the
  # program the lane requests: warming the drivers alone leaves the lane cold.
  # Naming a test path clears the inherited `not slow` filter, which collects all
  # of this file's cases and is exactly the program name the lane runs.
  compile_row forward-solve-lane --allow-pytest-failures pytest \
    "${repository_root}/tests/test_equilibrium_forward_solve.py" \
    -p no:cacheprovider -p cache_guard
  # The production point program, at the row window's 132-cell shape and at the
  # two coarse census builds the read requests. One process per arm, because an
  # interpreter retains every executable it compiles; the driver resolves each
  # arm's coupling through the caller's own fixture and records its receipt.
  readonly point_program="${repository_root}/scripts/prototypes/cached_point_program/measure.py"
  # The rows above point NOVA_ANALYTIC_ORACLE_CACHE at a local directory so a
  # fixture build writes beside them. The point program's census arms read the
  # certified machine store instead, so it is named explicitly here.
  point_machine_cache="$(
    HOME=/home/ITER/mcintos env -u NOVA_ANALYTIC_ORACLE_CACHE "${PYTHON}" -c \
      "import sys; sys.path.insert(0, '${repository_root}'); from tests.equilibrium.test_topology_read import _census_cache; print(_census_cache())"
  )" || point_machine_cache=''
  printf 'PREWARM_POINT_MACHINE_CACHE=%s\n' "${point_machine_cache}"
  export NOVA_CACHED_POINT_MACHINE_CACHE="${point_machine_cache}"
  compile_row cached-point-row-132 \
    "${point_program}" measure --arm row-132 \
    --receipt "${output_directory}/cached-point-row-132.json"
  compile_row cached-point-census-250 \
    "${point_program}" measure --arm census-250 \
    --receipt "${output_directory}/cached-point-census-250.json"
  compile_row cached-point-census-500 \
    "${point_program}" measure --arm census-500 \
    --receipt "${output_directory}/cached-point-census-500.json"
  # The 500-cell request has more than one certified census build in the store
  # and the resolver above takes the first, which holds 550 polygons. The
  # plan's 2,132-node arm is the neighbouring certified build (551 polygons) and
  # is a different program, so it is warmed by name rather than left cold.
  compile_row cached-point-census-2132 \
    "${point_program}" measure --arm census-2132 \
    --receipt "${output_directory}/cached-point-census-2132.json"

  # The production point program at the row window's 132-cell shape, the
  # 282-cell census build and the 2,132-node certified build. One process per
  # arm, because an interpreter retains every executable it compiles; the driver
  # resolves each arm's coupling through the caller's own fixture and records
  # its receipt.
  readonly point_program="${repository_root}/scripts/prototypes/cached_point_remeasure/measure.py"
  # The rows above point NOVA_ANALYTIC_ORACLE_CACHE at a local directory so a
  # fixture build writes beside them. The point program's census arms read the
  # certified machine store instead, so it is named explicitly here.
  point_machine_cache="$(
    HOME=/home/ITER/mcintos env -u NOVA_ANALYTIC_ORACLE_CACHE "${PYTHON}" -c \
      "import sys; sys.path.insert(0, '${repository_root}'); from tests.equilibrium.test_topology_read import _census_cache; print(_census_cache())"
  )" || point_machine_cache=''
  printf 'PREWARM_POINT_MACHINE_CACHE=%s\n' "${point_machine_cache}"
  export NOVA_CACHED_POINT_MACHINE_CACHE="${point_machine_cache}"
  compile_row cached-point-row-132 \
    "${point_program}" measure --arm row-132 \
    --receipt "${output_directory}/cached-point-row-132.json"
  compile_row cached-point-census-250 \
    "${point_program}" measure --arm census-250 \
    --receipt "${output_directory}/cached-point-census-250.json"
  compile_row cached-point-census-500 \
    "${point_program}" measure --arm census-500 \
    --receipt "${output_directory}/cached-point-census-500.json"
  # The 500-cell request has more than one certified census build in the store
  # and the resolver above takes the first, which holds 550 polygons. The
  # plan's 2,132-node arm is the neighbouring certified build (551 polygons) and
  # is a different program, so it is warmed by name rather than left cold.
  compile_row cached-point-census-2132 \
    "${point_program}" measure --arm census-2132 \
    --receipt "${output_directory}/cached-point-census-2132.json"

  # A pre-warm that exits 0 while persisting nothing is the failure this job
  # cannot report from its own rows alone: the receipts record compile cost
  # whether or not the write reached the disk, so the directory is counted.
  local served_entries
  served_entries="$(
    "${PYTHON}" -c 'import sys; import cache_guard; print(cache_guard.program_key_entry_count(sys.argv[1]))' "${served_directory}"
  )"
  printf 'PREWARM_SERVED_ENTRIES=%s\n' "${served_entries}"
  if [[ "${served_entries}" -eq 0 ]]; then
    printf 'PREWARM_UNPERSISTED_DIRECTORY=%s\n' "${served_directory}"
    status=1
  fi

  "${PYTHON}" "${LANE_DIRECTORY}/prewarm_rows.py" count-autotune \
    "${served_directory}" || status=$?
  if [[ "${status}" -eq 0 ]]; then
    "${PYTHON}" "${LANE_DIRECTORY}/publish_prewarm_pin.py" \
      --receipt "${receipt}" --pin "${pin}" --revision "${actual_revision}" || status=$?
  fi

  printf 'PREWARM_EXIT_STATUS=%s\n' "${status}"
  printf 'PREWARM_END=%(%Y-%m-%dT%H:%M:%S%z)T\n' -1
  return "${status}"
}

if [[ "${1:-}" == '--payload' ]]; then
  set +e
  run_payload "$@"
  payload_status=$?
  exit "${payload_status}"
fi

log_path=''
foreground=false
dry_run=false
while (($#)); do
  case "$1" in
    --log)
      if (($# < 2)); then
        printf '%s\n' 'error: --log requires a path' >&2
        usage >&2
        exit 2
      fi
      log_path=$2
      shift 2
      ;;
    --wait)
      foreground=true
      shift
      ;;
    --dry-run)
      dry_run=true
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      break
      ;;
  esac
done

if [[ -z "${log_path}" ]]; then
  printf '%s\n' 'error: --log is required' >&2
  usage >&2
  exit 2
fi

# Keep the compiled source revision selectable when the launcher resides in a
# different worktree from the checkout whose revision the lane pins.
readonly repository_root="$(realpath -e -- "${NOVA_PREWARM_SOURCE_ROOT:-$(git -C "${LANE_DIRECTORY}/../.." rev-parse --show-toplevel)}")"
readonly source_revision="$(git -C "${repository_root}" rev-parse HEAD)"
readonly script_path="$(realpath -e -- "${BASH_SOURCE[0]}")"
readonly resolved_log="$(realpath -m -- "${log_path}")"
readonly log_directory="$(dirname "${resolved_log}")"

submission=(
  sbatch
  --parsable
  --job-name=nova-h200-prewarm
  --partition=betelgeuse
  --reservation=gpu_0003_grpA
  --nodes=1
  --ntasks=1
  --cpus-per-task=4
  --gpus=h200:1
  --mem=128G
  --time=01:30:00
  --chdir="${repository_root}"
  --output="${resolved_log}"
  --error="${resolved_log}"
  --export="ALL,NOVA_PREWARM_EXPECTED_REVISION=${source_revision},NOVA_PREWARM_REPOSITORY_ROOT=${repository_root},NOVA_PREWARM_LANE_DIRECTORY=${LANE_DIRECTORY}"
)
if [[ "${foreground}" == true ]]; then
  submission+=(--wait)
fi
submission+=("${script_path}" --payload)

if [[ "${dry_run}" == true ]]; then
  printf 'SOURCE_REVISION=%s\n' "${source_revision}"
  printf 'LOG_PATH=%s\n' "${resolved_log}"
  printf 'PINNED_ROOT=%s\n' "${NOVA_COMPILATION_CACHE_ROOT:-${DEFAULT_PINNED_ROOT}}"
  printf 'SUBMIT_COMMAND='
  printf '%q ' "${submission[@]}"
  printf '\n'
  exit 0
fi

if [[ -e "${resolved_log}" ]]; then
  printf 'error: refusing to overwrite existing log %s\n' "${resolved_log}" >&2
  exit 2
fi

mkdir -p -- "${log_directory}" 2>/dev/null || true
set +e
submission_output="$("${submission[@]}")"
submission_status=$?
set -e
printf 'SLURM_SUBMISSION=%s\n' "${submission_output}"
if [[ "${foreground}" == true ]]; then
  printf 'SLURM_WAIT_EXIT_STATUS=%s\n' "${submission_status}"
fi
exit "${submission_status}"
