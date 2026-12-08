#!/bin/bash
# Runs once per node inside the container (from run_stage.sbatch). Node 0: Ray head, waits for 8 GPUs, runs the
# stage with MILES_SCRIPT_EXTERNAL_RAY=1. Node 1: Ray worker. Stops with rc 96 before anything starts if a GPU of
# either node is already in use. Same layout as the native Miles H100 handoff and the INK-56 binding handoff.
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
# NCCL / Gloo bootstrap sockets go on the interface that routes to the Ray head (route_ifname.py): on multi-homed
# nodes their own pick can be an address the other node cannot reach. WS2_SOCKET_IFNAME: auto (default), off (leave
# NCCL / Gloo to choose), or an interface name. An NCCL_SOCKET_IFNAME passed in NCCL_EXTRA wins. The name is kept
# out of the run directory; socket_ifname_node<N>.txt records only how it was chosen.
IFSRC=preset; IFN=
if [ -z "${NCCL_SOCKET_IFNAME:-}" ]; then
  case "${WS2_SOCKET_IFNAME:-auto}" in
    off) IFSRC=off ;;
    auto) IFN=$(python3 "$THIS/scripts/route_ifname.py" "$MASTER_ADDR" 2>/dev/null); IFSRC=auto ;;
    *) IFN=$WS2_SOCKET_IFNAME; IFSRC=override ;;
  esac
  if [ -n "$IFN" ]; then
    export NCCL_SOCKET_IFNAME=$IFN GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$IFN}
  elif [ "$IFSRC" = auto ]; then IFSRC=auto-not-found; fi
fi
echo "socket_ifname=$IFSRC" > "$RUN/socket_ifname_node$N.txt"
env | grep -E "^NCCL_" | sed -E 's/^(NCCL_SOCKET_IFNAME)=.*/\1=<set>/' | sort > "$RUN/nccl_env_node$N.txt"
# The Ray daemons must NOT carry RL_KERNEL_INKLING2_*: each run sets them for its own job only (ws2_env.sh), and
# the RL-Kernel bootstrap copies them into that job's runtime_env.
env | grep -E "^RL_KERNEL_INKLING2_" > "$RUN/strict_env_at_ray_start_node$N.txt"
unset $(env | grep -oE "^RL_KERNEL_INKLING2_[A-Z_]+") 2>/dev/null
nvidia-smi > "$RUN/nvidia-smi-start-node$N.txt" 2>&1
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
exit $rc
