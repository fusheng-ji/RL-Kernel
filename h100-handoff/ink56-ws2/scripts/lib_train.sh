# Sourced by the stage scripts: run_miles <num_rollout> "<extra args>" <subdir>  -> $RUN/<subdir>/train.log
# NODES=2 (default): 2 x 4 H100 on the external Ray cluster of node_entry.sh, with the deviations the native Miles
#   H100 handoff needed (EP8 because the recipe derives EP from num_gpus_per_node; TP1 engines at memory fraction
#   0.80 because 0.55 does not hold the BF16 weights on 80 GB).
# NODES=1: one 8-GPU node (the B200 dry run), the unchanged recipe arguments; Miles starts its own Ray.
# scripts/run_inkling2_mini.py is the unchanged Miles file (same recipe_sha256 everywhere). Every arm of a comparison
# gets the same arguments; only the RL_KERNEL_INKLING2_* environment (ws2_env.sh) differs.
NODES=${NODES:-2}; GPN=${GPN:-4}; SG_TP=${SG_TP:-1}; SG_MEM=${SG_MEM:-0.80}
platform_args() {
  [ "$NODES" = 2 ] && echo "--expert-model-parallel-size 8 --rollout-num-gpus-per-engine $SG_TP --sglang-mem-fraction-static $SG_MEM"
  true
}
kill_engines() {
  [ "$NODES" = 2 ] || return 0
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
  { echo "NODES=$NODES GPN=$GPN SG_TP=$SG_TP SG_MEM=$SG_MEM start=$(date +%s)"; env | grep -E "^RL_KERNEL_INKLING2_" | sort
    echo "PYTHONPATH=${PYTHONPATH:-}"; echo "args=$2 $(platform_args)"; } > "$O/launch_env.txt"
  local SMI=
  if [ "$NODES" = 1 ]; then
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 5 > "$O/gpu_mem.csv" 2>/dev/null & SMI=$!
  fi
  timeout --kill-after=60 ${RUN_TIMEOUT:-0} python3 -c "
import sys
from scripts.run_inkling2_mini import ScriptArgs, execute
execute(ScriptArgs(num_nodes=int(sys.argv[6]), num_gpus_per_node=int(sys.argv[7]), num_rollout=int(sys.argv[1]), model_dir=sys.argv[2], data_dir=sys.argv[3], output_dir=sys.argv[4], extra_args=sys.argv[5]))
" "$1" "$WORK/models" "$WORK/datasets" "$O/out" "$2 $(platform_args)" "$NODES" "$GPN" > "$O/train.log" 2>&1
  local rc=$?
  [ -n "$SMI" ] && kill $SMI 2>/dev/null
  echo "end=$(date +%s)" >> "$O/launch_env.txt"
  echo "train rc=$rc" | tee -a "$O/train.log"
  if [ "$NODES" = 1 ]; then
    mkdir -p "$O/ray_logs" && cp -r /tmp/ray/session_latest/logs/. "$O/ray_logs/" 2>/dev/null
    ray stop --force >/dev/null 2>&1; sleep 5
  fi
  kill_engines
  return $rc
}
