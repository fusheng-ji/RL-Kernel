#!/usr/bin/env bash
# AReaL root cause, vLLM CUDA graph capture of the RL-Kernel arm (reviewer, 2026-11-28): G1-G4, 2 nodes x 4 GPUs.
# Launch as in R1: top-level `srun --overlap --ntasks=1` steps (all the job's CPUs), started from a plain login shell;
# fresh Ray cluster per run; no CUDA_HOME; driver from the output dir; default 300 s health timeout.
# --arms rlkernel --steps 2, sync, --vllm-execution graph (areal_run_verify.sh). The FA4 CuTe DSL cache dir is set
# explicitly (FLASH_ATTENTION_CUTE_DSL_CACHE_DIR in the driver env; launch.py passes it into the arm env), node-local.
#   G1 vLLM on the driver node (rlk_actor_node on the worker), cold cache   G2 = G1 placement, warm (G1's dir)
#   G3 vLLM on the other node (rlk_actor_node on the head),  cold cache    G4 = G3 placement, warm (G3's dir)
# Stops after G4, or when 75 min have passed. usage (login shell): bash areal_gc.sh JOB
D=$(cd "$(dirname "$0")" && pwd); source "$D/common.sh"
J=${1:?job id}
R=$OUT/areal-rootcause/graph-capture
[ -e "$R" ] && { log "STOP: $R exists"; exit 1; }
mkdir -p "$R"
env | grep ^SLURM_ | sort > "$R/launch-shell-slurm-env-before.txt"
for v in SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE \
         $(env | grep -oE '^SLURM_CPU_BIND[A-Z_]*'); do unset "$v"; done
env | grep ^SLURM_ | sort > "$R/launch-shell-slurm-env-after.txt"
unset CUDA_HOME CUDA_PATH RLK_AREAL_WORKERS_READY_TIMEOUT FLASH_ATTENTION_CUTE_DSL_CACHE_DIR
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '/cuda13_home/' | paste -sd:); export PATH
B=${AREAL_BUNDLE:-$H/areal-rlkg-1121}; <CLUSTER>=$B/<BUNDLE_SCRIPTS_DIR>
export RLK_TMPDIR=${RLK_TMPDIR:-/tmp/rlk-$(id -u)}
# shellcheck disable=SC1091
source "$B/activate.sh" >/dev/null
export RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node
mapfile -t N < <(nodes_of "$J"); NA=${N[0]}; NB=${N[1]}
scontrol show job "$J" | grep -E 'CPUs/Task|TRES' > "$R/job-cpus-tres.txt"
busy=$(squeue -h -s -j "$J" -o '%i' | grep -v '\.batch$' | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: areal G: job has $busy other steps"; exit 1; }
T0=$(date +%s); LIMIT=$((75 * 60))
SERIES=/tmp/rlkgc-$(date -u +%m%d%H%M)        # node-local, new; no user name in the path
REC='echo "host=$(hostname -s | md5sum | cut -c1-6) date=$(date -u +%FT%TZ)"; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/self/status; echo "nproc $(nproc)"'
SNAP='echo "== $(date -u +%FT%TZ) host=$(hostname -s | md5sum | cut -c1-6)"; uptime; echo "-- top 10 by CPU"
ps -eo pid,nlwp,psr,pcpu,comm --sort=-pcpu | head -11
for p in $(pgrep -u "$USER" -f "rpc_server|ray::|vllm|run_trainer|raylet|gcs_server|EngineCore"); do
  [ "$p" = "$$" ] && continue; grep -q "top 10 by CPU" /proc/$p/cmdline 2>/dev/null && continue
  echo "-- pid $p"; ps -o pid,nlwp,psr,pcpu,args -p "$p" | tail -n +2 | cut -c1-300
  taskset -cp "$p" 2>&1; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/$p/status 2>/dev/null
done'
my_steps() { squeue -h -s -j "$J" -o '%i|%j' | awk -F'|' '$2 ~ /^areal_gc_/ {print $1}'; }
stop_mine() { local s; for s in $(my_steps); do echo "$s" >> "$R/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(my_steps)" ] && return 0; sleep 5; done; log "areal G: own steps still alive"; }
on_both() {  # on_both OUTPREFIX CMD : run CMD on both nodes, append to OUTPREFIX-node-{a,b}.txt
  local p; for p in a:$NA b:$NB; do
    srun --jobid="$J" --overlap -w "${p#*:}" --ntasks=1 -J areal_gc_util bash -c "$2" >> "$1-node-${p%%:*}.txt" 2>&1
  done; }
cache_stat() { on_both "$R/$1/cache" "echo \"== $2 \$(date -u +%FT%TZ) $3\"; if [ -d $3 ]; then echo files=\$(find $3 -type f | wc -l) bytes=\$(du -sb $3 | cut -f1); else echo absent; fi"; }

# once: RL-Kernel of the bundle, _C path, rope_apply_sm90
{ sed -n '/^RL-Kernel-areal/,/^ *adds/p' "$B/VERSIONS.txt"
  (cd "$B/RL-Kernel-areal" && git rev-parse HEAD 2>&1 | head -1)
  srun --jobid="$J" --overlap -w "$NA" --ntasks=1 -J areal_gc_util bash -c "cd /tmp && python -c \"from rl_engine.backends.extension import _C; print('_C', _C.__file__); print('rope_apply_sm90', hasattr(_C, 'rope_apply_sm90'))\"" 2>&1 | grep -E '^_C |^rope_apply_sm90'
} > "$R/rlkernel-build.txt" 2>&1

run_g() {  # run_g NAME HEAD_RES WORKER_RES CACHE_DIR
  local G=$1 HR=$2 WR=$3 CD=$4 O=$R/$1 RD=$R/$1/run
  if [ $(( $(date +%s) - T0 )) -gt $LIMIT ]; then log "areal G: 75 min passed, $G not run"; echo "$G not run: 75 min limit" >> "$R/STOP.txt"; return 1; fi
  mkdir -p "$O/logs" "$O/snap"
  cache_stat "$G" before "$CD"
  log "areal $G start (cache $CD)"
  RAY_NODE_RESOURCES="$HR" setsid nohup srun --jobid="$J" --overlap -w "$NA" --ntasks=1 -J areal_gc_head \
    bash -c "{ $REC; } > '$O/step-head.txt' 2>&1; exec bash '$<CLUSTER>/start_ray.sh' head" > "$O/logs/ray_head.log" 2>&1 &
  local HIP="" i g ok=0
  for _ in $(seq 1 40); do
    grep -q 'already running' "$O/logs/ray_head.log" 2>/dev/null && { log "STOP: areal $G: Ray already running"; stop_mine; return 2; }
    HIP=$(grep -oE 'RAY_ADDRESS=[0-9.]+:' "$O/logs/ray_head.log" 2>/dev/null | head -1 | sed 's/RAY_ADDRESS=//;s/:$//')
    [ -n "$HIP" ] && break; sleep 5
  done
  [ -n "$HIP" ] || { log "STOP: areal $G: no head address"; stop_mine; return 2; }
  RAY_NODE_RESOURCES="$WR" setsid nohup srun --jobid="$J" --overlap -w "$NB" --ntasks=1 -J areal_gc_worker \
    bash -c "{ $REC; } > '$O/step-worker.txt' 2>&1; exec bash '$<CLUSTER>/start_ray.sh' worker '$HIP'" > "$O/logs/ray_worker.log" 2>&1 &
  for i in $(seq 1 12); do
    g=$(srun --jobid="$J" --overlap -w "$NA" --ntasks=1 -J areal_gc_probe bash -c \
      "unset \$(env | cut -d= -f1 | grep ^SLURM_); source $B/activate.sh; RAY_ADDRESS=${HIP}:26379 timeout 90 python -c 'import ray; ray.init(); print(ray.cluster_resources().get(\"GPU\")); ray.shutdown()'" 2>/dev/null | tail -1)
    echo "probe=$i gpus=${g:-none}" >> "$O/ray-probe.txt"
    [[ "$g" =~ ^8(\.0)?$ ]] && { ok=1; break; }
    sleep 20
  done
  [ $ok = 1 ] || { log "STOP: areal $G: Ray not ready with 8 GPUs"; stop_mine; return 2; }
  mkdir -p "$RD"
  FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=$CD srun --jobid="$J" --overlap -w "$NA" --ntasks=1 -J areal_gc_driver \
    bash -c "{ $REC; } > '$O/step-driver.txt' 2>&1; exec bash '$D/areal_run_verify.sh' '$HIP' '$RD' --arms rlkernel --steps 2" \
    > "$O/driver.log" 2>&1 &
  local DRV=$! t1; t1=$(date +%s)
  # snapshots on both nodes every 30 s from the driver start until the graph capture finished (or 15 min)
  while kill -0 $DRV 2>/dev/null; do
    local rl; rl=$(find "$RD" -name rollout.log 2>/dev/null | head -1)
    if [ -n "$rl" ] && grep -aq 'Graph capturing finished' "$rl"; then on_both "$O/snap/snap" "$SNAP"; break; fi
    [ $(( $(date +%s) - t1 )) -gt 900 ] && break
    on_both "$O/snap/snap" "$SNAP"
    sleep 30
  done
  while kill -0 $DRV 2>/dev/null; do
    if [ $(( $(date +%s) - T0 )) -gt $LIMIT ]; then log "areal $G: 75 min passed during the run, stopped"; echo "$G stopped at the 75 min limit" >> "$R/STOP.txt"; stop_mine; break; fi
    sleep 20
  done
  wait $DRV; local drc=$?
  python3 - "$RD" > "$O/trust.txt" <<'PY'
import json, os, sys
r = sys.argv[1]
try:
    j = json.load(open(os.path.join(r, "rlkernel/run.json")))
    n = sum(1 for _ in open(os.path.join(r, "rlkernel/stats.jsonl"))) if os.path.exists(os.path.join(r, "rlkernel/stats.jsonl")) else 0
    ae = j.get("arm_env", {})
    print(f"returncode={j.get('returncode')} stats_lines={n}")
    print("arm_env FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=" + str(ae.get("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR")))
    print("arm_env FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=" + str(ae.get("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED")))
except Exception as e:
    print(f"parse_err={e}")
PY
  local rl; rl=$(find "$RD" -name rollout.log 2>/dev/null | head -1)
  { echo "rollout.log: ${rl#$RD/}"
    [ -n "$rl" ] && tr '\r' '\n' < "$rl" | grep -anE 'EngineCore|Profiling CUDA graph memory|Capturing CUDA graphs|Graph capturing finished|health|Health|timed out|Timeout|TimeoutError|Uvicorn running|Application startup complete|Started server' \
      | awk '/Capturing CUDA graphs/ {c[++n]=$0; next} {print} END {if (n) {print "first capture progress: " c[1]; print "last capture progress:  " c[n]; print "capture progress lines: " n}}' | cut -c1-400
  } > "$O/timeline.txt"
  cache_stat "$G" after "$CD"
  stop_mine
  log "areal $G done driver_exit=$drc $(head -1 "$O/trust.txt") $(grep -m1 -o 'Graph capturing finished in [0-9.]* secs' "$O/timeline.txt")"
  return 0
}

C12=$SERIES/cute-g12; C34=$SERIES/cute-g34
on_both "$R/series" "test -e $SERIES && echo exists $SERIES || { mkdir -p $C12 $C34 && echo created $SERIES; }"
grep -q exists "$R"/series-node-*.txt && { log "STOP: areal G: $SERIES exists on a node"; exit 1; }
ACT='{"rlk_actor_node": 1}'
run_g G1 "" "$ACT" "$C12" || exit 1
run_g G2 "" "$ACT" "$C12" || exit 1
run_g G3 "$ACT" "" "$C34" || exit 1
run_g G4 "$ACT" "" "$C34" || exit 1
log "areal G1-G4 done in $(( ($(date +%s) - T0) / 60 )) min"
