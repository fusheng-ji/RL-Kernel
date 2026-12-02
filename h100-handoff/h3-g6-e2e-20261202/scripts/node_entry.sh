#!/bin/bash
# Once per node (srun, one task per node). Node 0: Ray head, waits for both nodes' GPUs, runs the arm. Node 1: Ray
# worker until node 0 is done. Both: an idle-GPU check first, an nvidia-smi sampler, the optional ballast.
set -u
N=${SLURM_NODEID:?}
source "$SITE"
source "$THIS_DIR/env_common.sh"
MYIP=$(getent ahostsv4 "$(hostname)" | awk 'NR==1{print $1}')
[[ $N == 0 ]] && MYIP=$MASTER_ADDR
NG=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l)
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv,noheader > "$RUN/gpus_node$N.txt"
echo "node $N: gpus=$NG busy=$busy nproc=$(nproc)" > "$RUN/node$N.txt"
if [[ $NG != 4 || $busy != 0 ]]; then
  echo "node $N: expected 4 idle GPUs, got $NG with $busy in use; not started" | tee -a "$RUN/node$N.txt"
  [[ $N == 0 ]] && touch "$RUN/.done"
  [[ $N == 1 ]] && touch "$RUN/.node1_refused"
  exit 96
fi
env | grep -E "^NCCL_" | sort > "$RUN/nccl_env_node$N.txt"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > "$RUN/smi_node$N.csv" & MON=$!
if [[ -n ${BALLAST_FREE_MIB:-} ]]; then
  python "$THIS_DIR/ballast.py" > "$RUN/ballast_node$N.txt" 2>&1 & MON="$MON $!"
  for i in $(seq 120); do [[ $(wc -l < "$RUN/ballast_node$N.txt") -ge 4 ]] && break; sleep 1; done
fi
RA="$MASTER_ADDR:$RAY_PORT"
# Ray >= 2.5x turns token authentication on for `ray start --head` (with ~/.ray/auth_token), while a joining
# node and the driver default to no token, so node 1 was refused. One token per job, on shared storage (0600),
# given explicitly to the head, the worker and the driver (they inherit this environment).
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$RUN/.ray_auth_token.$SLURM_JOB_ID
PORTS="--node-manager-port=$((RAY_PORT + 1)) --object-manager-port=$((RAY_PORT + 2)) --dashboard-agent-listen-port=$((RAY_PORT + 3)) --metrics-export-port=$((RAY_PORT + 4)) --min-worker-port=$((RAY_PORT + 100)) --max-worker-port=$((RAY_PORT + 999))"
if [[ $N == 0 ]]; then
  rm -f "$RUN/.done"
  (umask 077; python -c 'import secrets; print(secrets.token_hex(32))' > "$RAY_AUTH_TOKEN_PATH.tmp") \
    && mv "$RAY_AUTH_TOKEN_PATH.tmp" "$RAY_AUTH_TOKEN_PATH"
  ray start --head --node-ip-address "$MASTER_ADDR" --port "$RAY_PORT" --num-gpus 4 --include-dashboard=false \
    --temp-dir "$RAY_TMPDIR" $PORTS --disable-usage-stats > "$RUN/ray_head.log" 2>&1 \
    || echo "ray head start failed (see ray_head.log)" | tee -a "$RUN/node0.txt"
  g=0
  for i in $(seq 120); do
    g=$(RAY_ADDRESS=$RA timeout 60 python -c "import ray; ray.init(logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>> "$RUN/ray_probe.err" | tail -1)
    [[ ${g:-0} -ge 8 ]] && break
    [[ -e $RUN/.node1_refused ]] && break
    sleep 5
  done
  echo "ray GPUs=${g:-0}" | tee "$RUN/ray_gpus.txt"
  if [[ ${g:-0} -ge 8 ]]; then
    RAY_ADDRESS=$RA NNODES=2 bash "$THIS_DIR/run_arm.sh"; rc=$?
  else
    echo "node 1 did not join"; rc=97
  fi
  touch "$RUN/.done"
  cp -r "$RAY_TMPDIR"/session_latest/logs "$RUN/ray_logs_node0" 2>/dev/null
else
  for i in $(seq 120); do [[ -s $RAY_AUTH_TOKEN_PATH ]] && break; sleep 5; done  # node 0 writes it
  for i in $(seq 60); do
    ray start --address "$RA" --node-ip-address "$MYIP" --num-gpus 4 --temp-dir "$RAY_TMPDIR" $PORTS \
      --disable-usage-stats > "$RUN/ray_worker.log" 2>&1 && break
    sleep 5
  done
  while [[ ! -e $RUN/.done ]]; do sleep 10; done
  cp -r "$RAY_TMPDIR"/session_latest/logs "$RUN/ray_logs_node1" 2>/dev/null
  rc=0
fi
sleep 5; kill $MON 2>/dev/null
ray stop --force > /dev/null 2>&1
[[ $N == 0 ]] && rm -f "$RAY_AUTH_TOKEN_PATH"
rm -rf "${TMPDIR:?}" "${RAY_TMPDIR:?}"
exit $rc
