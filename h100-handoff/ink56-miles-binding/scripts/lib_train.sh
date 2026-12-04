# Sourced by m2_ep8.sh: run_miles <num_rollout> "<extra args>" <subdir>  -> $RUN/<subdir>/train.log
# Two nodes x 4 H100 on the external Ray cluster of node_entry.sh. scripts/run_inkling2_mini.py is the unchanged
# Miles file (same recipe_sha256 as on B200); ScriptArgs(num_nodes=2, num_gpus_per_node=4) and the H100 arguments
# below are the deviations the native Miles H100 handoff needed (EP8 because the recipe derives EP from
# num_gpus_per_node; TP1 engines at memory fraction 0.80 because 0.55 does not hold the BF16 weights on 80 GB).
# Both arms of every comparison here get the same deviations.
SG_TP=${SG_TP:-1}; SG_MEM=${SG_MEM:-0.80}
h100_args() { echo "--expert-model-parallel-size 8 --rollout-num-gpus-per-engine $SG_TP --sglang-mem-fraction-static $SG_MEM"; }
kill_engines() {
  python3 -c "
from ray.job_submission import JobSubmissionClient
c = JobSubmissionClient('http://127.0.0.1:8265')
for j in c.list_jobs():
    if str(j.status).split('.')[-1] in ('PENDING', 'RUNNING'): print('stopping', j.submission_id, c.stop_job(j.submission_id))
" >> "$RUN/kill_engines.log" 2>&1 || true
  python3 -c "import miles.utils.external_utils.command_utils.legacy as U; U.exec_command_multi_node('pkill -9 -f \"[s]glang.launch_server\"; sleep 3; true')" > /dev/null 2>&1 || true
}
run_miles() {
  local O=$RUN/$3; mkdir -p "$O"
  cd /root/miles
  kill_engines
  { echo "SG_TP=$SG_TP SG_MEM=$SG_MEM"; env | grep -E "^RL_KERNEL_INKLING2_" | sort; echo "PYTHONPATH=${PYTHONPATH:-}"; } > "$O/launch_env.txt"
  timeout --kill-after=60 ${RUN_TIMEOUT:-0} python3 -c "
import sys
from scripts.run_inkling2_mini import ScriptArgs, execute
execute(ScriptArgs(num_nodes=2, num_gpus_per_node=4, num_rollout=int(sys.argv[1]), model_dir=sys.argv[2], data_dir=sys.argv[3], output_dir=sys.argv[4], extra_args=sys.argv[5]))
" "$1" "$WORK/models" "$WORK/datasets" "$O/out" "$2 $(h100_args)" > "$O/train.log" 2>&1
  local rc=$?
  echo "train rc=$rc" | tee -a "$O/train.log"
  kill_engines
  return $rc
}
