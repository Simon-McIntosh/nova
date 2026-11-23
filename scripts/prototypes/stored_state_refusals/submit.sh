#!/usr/bin/env bash
# Submit one stored-state refusal runner as one batch job.
#
#   submit.sh --log /abs/path.log [--runner run_cases.py] [--rung h200|titan]
#
# The runner is named by ``--runner`` rather than spelled in a second script:
# every runner in this directory takes its output and figure directories from
# the same environment, so the partition rungs, payload and log header are one
# implementation.
#
# The H200 rung is submitted first and read with squeue; a job still PENDING on
# a resource or configuration reason after the bounded wait is cancelled and
# the titan rung is submitted instead.  Never chosen from a --test-only
# estimate.  Nothing here invokes uv: the payload runs the shared interpreter
# with PYTHONPATH, and this node's /tmp is node-local.
set -euo pipefail

readonly SHARED_PYTHON=/home/ITER/mcintos/Code/nova/.venv/bin/python
WORKTREE=$(git -C "$(dirname -- "$0")/../../.." rev-parse --show-toplevel)

# slurmstepd creates the INHERITED TMPDIR before the payload's own export runs,
# so a login-node /run/user/<uid> value cancels the job in zero seconds with an
# empty log. Set it here as well as inside the payload, and keep --output under
# the run directory rather than the node-local tmpfs.
export TMPDIR=/tmp

log=''
rung='h200'
wall='02:30:00'
cases=''
output_name='measurement'
job_name=''
seed_flux=''
runner='run_cases.py'
data_home=''
shards=()
tree=''
revision=''
while (($#)); do
  case "$1" in
    --log) log=$2; shift 2 ;;
    --rung) rung=$2; shift 2 ;;
    --time) wall=$2; shift 2 ;;
    --cases) cases=$2; shift 2 ;;
    --output-name) output_name=$2; shift 2 ;;
    --job-name) job_name=$2; shift 2 ;;
    --seed-flux) seed_flux=$2; shift 2 ;;
    --runner) runner=$2; shift 2 ;;
    --data-home) data_home=$2; shift 2 ;;
    --shard) shards+=("$2"); shift 2 ;;
    --tree) tree=$2; shift 2 ;;
    --revision) revision=$2; shift 2 ;;
    *) printf 'unknown argument %s\n' "$1" >&2; exit 2 ;;
  esac
done
[[ -n "${job_name}" ]] || job_name="stored-state-refusals-${output_name}"
[[ -n "${log}" ]] || { printf 'error: --log is required\n' >&2; exit 2; }
[[ ${log} = /* ]] || { printf 'error: --log must be absolute\n' >&2; exit 2; }
[[ -e ${log} ]] && { printf 'error: %s exists\n' "${log}" >&2; exit 2; }


readonly run_dir=$(dirname "${log}")
readonly output_dir="${run_dir}/${output_name}"
readonly figure_dir="${run_dir}/${output_name/measurement/figures}"
[[ -n ${tree} ]] || tree=${WORKTREE}
[[ ${tree} = /* ]] || { printf 'error: --tree must be absolute\n' >&2; exit 2; }
readonly tree
# A receipt must name a revision that CONTAINS the runner: a submission made
# from a dirty working tree would otherwise stamp the commit the tree sits on,
# which resolves to no runner at all and cannot be tied to what produced the
# arms. The suffix says the runner was not committed when it ran.
if [[ -z ${revision} ]]; then
  revision=$(git -C "${tree}" rev-parse HEAD)
  if [[ -n $(git -C "${tree}" status --porcelain -- \
      scripts/prototypes/stored_state_refusals 2>/dev/null) ]]; then
    revision="${revision}-dirty"
  fi
fi
readonly revision
readonly runner_path="scripts/prototypes/stored_state_refusals/${runner}"
[[ -f "${tree}/${runner_path}" ]] || {
  printf 'error: %s is not in %s\n' "${runner}" "${tree}" >&2
  exit 2
}
readonly runner_revision=$(git -C "${tree}" log -1 --format=%H -- "${runner_path}")
# The fixture machines are a zarr store under the user data directory. A run
# that reuses the shared store starts from the machines already built there;
# --data-home <dir> points it at that store instead of the run directory.
[[ -n ${data_home} ]] || data_home="${run_dir}/machine-cache"
mkdir -p "${output_dir}" "${figure_dir}" "${data_home}"

# A job that shards one measurement across cards runs one process per card, so
# the request is sized per card: two cores and 24G on titan, four cores and 64G
# on the H200.
count=${#shards[@]}
((count)) || count=1
if [[ ${rung} == h200 ]]; then
  partition_args=(--partition=betelgeuse --reservation=gpu_0003_grpA
    --cpus-per-task=4 --mem=$((64 * count))G)
elif [[ ${rung} == titan ]]; then
  partition_args=(--partition=titan
    --cpus-per-task=$((2 * count)) --mem=$((24 * count))G)
else
  partition_args=()
  printf 'error: unknown rung %s\n' "${rung}" >&2
  exit 2
fi
readonly payload_file="${run_dir}/stored-state-payload-${output_name}.sh"

# One unquoted word per shard: the first selected case set, or the --shard list.
case "${#shards[@]}" in
  0) cases_shards=(${cases}) ;;
  *) cases_shards=(${shards[@]}) ;;
esac
readonly cases_shards_text="${cases_shards[*]}"
cat > "${payload_file}" <<PAYLOAD
#!/usr/bin/env bash
set -uo pipefail
export TMPDIR=/tmp
unset UV_NO_SYNC UV_RUN_RECURSION_DEPTH
export PYTHONPATH="${tree}"
export JAX_PLATFORMS=cuda,cpu
export SOURCE_REVISION="${revision}"
export RUNNER_REVISION="${runner_revision}"
# The fixture machine is a zarr store under the user data directory. Point that
# at the shared store named by --data-home, so a machine already built is loaded
# rather than rebuilt after a wall expiry.
export XDG_DATA_HOME="${data_home}"
export STORED_STATE_REFUSALS_OUTPUT="${output_dir}"
export STORED_STATE_REFUSALS_FIGURES="${figure_dir}"
export STORED_STATE_REFUSALS_SEED_FLUX="${seed_flux}"
cd "${tree}"
run_shard() {
  local index=\$1
  local selection=\$2
  local shard_log="${log}"
  if [[ "${count}" -gt 1 ]]; then
    shard_log="\${log%.log}-shard\${index}.log"
  fi
  local destination="${output_dir}"
  local figures="${figure_dir}"
  if [[ -n \${selection} ]]; then
    destination="${output_dir}/shard\${index}"
    figures="${figure_dir}/shard\${index}"
    export CUDA_VISIBLE_DEVICES="\${index}"
  fi
  {
    printf 'STANDING_CASES_LOG revision=%s\n' "${revision}"
    printf 'WORKTREE=%s\n' "${tree}"
    printf 'RUNNER=%s revision=%s\n' "${runner}" "${runner_revision}"
    printf 'SHARD=%s/%s CASES=%s CUDA_VISIBLE_DEVICES=%s\n' \
      "\${index}" "${count}" "\${selection}" "\${CUDA_VISIBLE_DEVICES:-all}"
    printf 'MEASUREMENT_MODULE=%s\n' "${WORKTREE}/tests/test_magnetics_fit_efit_comparison.py"
    printf 'COMMAND=%s -u %s %s\n' "${SHARED_PYTHON}" "${runner_path}" "\${selection}"
  } > "\${shard_log}"
  STORED_STATE_REFUSALS_OUTPUT="\${destination}" \
  STORED_STATE_REFUSALS_FIGURES="\${figures}" \
    "${SHARED_PYTHON}" -u "${runner_path}" "\${selection}" >> "\${shard_log}" 2>&1
  local code=\$?
  printf 'EXIT=%s\n' "\${code}" >> "\${shard_log}"
  return "\${code}"
}
selection_list=(${cases_shards_text})
statuses=()
pids=()
for index in "\${!selection_list[@]}"; do
  run_shard "\${index}" "\${selection_list[\${index}]}" &
  pids+=("\$!")
done
status=0
for pid in "\${pids[@]}"; do
  wait "\${pid}" || status=1
done
printf 'SHARDS=%s\n' "\${#pids[@]}" >> "${log}"
printf 'EXIT=%s\n' "\${status}" >> "${log}"
exit "\${status}"
PAYLOAD
chmod +x "${payload_file}"

readonly job=$(sbatch --parsable "${partition_args[@]}" --gres=gpu:${count} \
  --job-name="${job_name}" \
  --time="${wall}" \
  --output="${run_dir}/slurm-%j.out" --wrap="bash ${payload_file}")
printf 'SUBMITTED rung=%s job=%s log=%s payload=%s\n' \
  "${rung}" "${job}" "${log}" "${payload_file}"
