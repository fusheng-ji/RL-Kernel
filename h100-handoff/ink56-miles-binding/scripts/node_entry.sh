#!/bin/bash
# Runs once per node inside the container (from run_stage.sbatch). Node 0: Ray head, waits for 8 GPUs, runs the
# stage with MILES_SCRIPT_EXTERNAL_RAY=1. Node 1: Ray worker. Stops with rc 96 before anything starts if a GPU of
# either node is already in use. Same layout as the native Miles H100 handoff (handoff/h100-miles-inkling2-20261126).
# args: <stage script> [args...]
set -u
STAGE=$1; shift
N=${SLURM_NODEID:?}
cd /root/miles
MYIP=$(getent ahostsv4 "$(hostname)" | awk 'NR==1{print $1}')
[ "$N" = 0 ] && MYIP=$MASTER_ADDR
bash "$THIS/scripts/gpu_idle_check.sh" "$RUN/gpu_check_node$N" > "$RUN/.gpucheck_node$N" 2>&1; GC=$?
if [ "$GC" != 0 ]; then
  [ "$N" = 0 ] && touch "$RUN/.done"
  echo "node $N: $(cat "$RUN/.gpucheck_node$N"); stage not started"; exit 96
fi
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 5 > "$RUN/gpu_mem_node$N.csv" 2>/dev/null & MON="$!"
mkdir -p "$RUN/fr"
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000} TORCH_NCCL_DUMP_ON_TIMEOUT=1 \
       TORCH_FR_DUMP_TEMP_FILE=$RUN/fr/node${N}_rank_
# NCCL_EXTRA (NCCL_P2P_PXN_LEVEL=0 on the native H100 runs) is exported before `ray start` on both nodes
if [ -n "${NCCL_EXTRA:-}" ]; then export $NCCL_EXTRA; fi
env | grep -E "^NCCL_" | sort > "$RUN/nccl_env_node$N.txt"
# The Ray daemons must NOT carry the strict switch: each run sets it for its own job only (strict_env.sh), and
# the RL-Kernel bootstrap copies it into that job's runtime_env.
env | grep -E "^RL_KERNEL_INKLING2_" > "$RUN/strict_env_at_ray_start_node$N.txt"
unset $(env | grep -oE "^RL_KERNEL_INKLING2_[A-Z_]+") 2>/dev/null
nvidia-smi > "$RUN/nvidia-smi-start-node$N.txt" 2>&1
# SGLang leaves sglang_loads_*.shm in /dev/shm after its engines exit; record the state, remove only this run's
ls -1 /dev/shm > "$RUN/shm_before_node$N.txt" 2>&1
if [ "$N" = 0 ]; then
  rm -f "$RUN/.done"
  ray stop --force >/dev/null 2>&1
  ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus 4 --disable-usage-stats > "$RUN/ray_head.log" 2>&1
  for i in $(seq 120); do
    g=$(python3 -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null)
    [ "${g:-0}" -ge 8 ] && break
    grep -q busy "$RUN/.gpucheck_node1" 2>/dev/null && break
    sleep 5
  done
  echo "ray GPUs=${g:-0}" | tee "$RUN/ray_gpus.txt"
  if grep -q busy "$RUN/.gpucheck_node1" 2>/dev/null; then
    echo "node 1: $(cat "$RUN/.gpucheck_node1"); stage not started"; rc=96
  elif [ "${g:-0}" -ge 8 ]; then
    export MILES_SCRIPT_EXTERNAL_RAY=1
    bash "$STAGE" "$@"; rc=$?
  else
    echo "worker node did not join"; rc=97
  fi
  touch "$RUN/.done"
  mkdir -p "$RUN/ray_logs" && cp -r /tmp/ray/session_latest/logs/. "$RUN/ray_logs/" 2>/dev/null
else
  for i in $(seq 120); do
    ray start --address="$MASTER_ADDR:6379" --num-gpus 4 --node-ip-address "$MYIP" --disable-usage-stats > "$RUN/ray_worker.log" 2>&1 && break
    sleep 5
  done
  while [ ! -e "$RUN/.done" ]; do sleep 10; done
  mkdir -p "$RUN/ray_logs_node1" && cp -r /tmp/ray/session_latest/logs/. "$RUN/ray_logs_node1/" 2>/dev/null
  rc=0
fi
sleep 5; kill $MON 2>/dev/null
ray stop --force >/dev/null 2>&1
for f in /dev/shm/sglang_loads_*; do
  [ -e "$f" ] || continue
  grep -qxF "$(basename "$f")" "$RUN/shm_before_node$N.txt" && continue
  rm -f "$f" && echo "$f" >> "$RUN/shm_removed_node$N.txt"
done
ls -1 /dev/shm > "$RUN/shm_after_node$N.txt" 2>&1
exit $rc
