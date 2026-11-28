#!/usr/bin/env bash
# AReaL root-cause test R1 (reviewer, 2026-11-28): layout L1 of attempt 3, but launched like the original
# <BUNDLE_SCRIPTS_DIR>/restart_ray.sh + run_verify.sh: three separate top-level `srun --overlap --ntasks=1` steps (Ray head on node-a
# with rlk_actor_node, Ray worker on node-b, verify driver on node-a), no -c / --cpus-per-task / --cpu-bind /
# --gres=none, started from a plain login shell (not inside any step). Everything else as attempt 3 L1.
# Records the cluster's CPU settings, each step's CPU set at start, and 60 s snapshots on both nodes.
# usage (from a login shell, no SLURM_* step variables): bash areal_rc_r1.sh JOB
D=$(cd "$(dirname "$0")" && pwd); source "$D/common.sh"
J=${1:?job id}
R=$OUT/areal-rootcause/R1; RDIR=$R/run
[ -e "$R" ] && { log "STOP: $R exists"; exit 1; }
mkdir -p "$R/snap" "$R/logs"
# --- launching shell: record, then unset what decides the CPU count of a top-level srun
env | grep ^SLURM_ | sort > "$R/launch-shell-slurm-env-before.txt"
for v in SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE \
         $(env | grep -oE '^SLURM_CPU_BIND[A-Z_]*'); do unset "$v"; done
env | grep ^SLURM_ | sort > "$R/launch-shell-slurm-env-after.txt"
# same environment as attempt 3's u_areal.sh: no CUDA_HOME, bundle venv active, same RLK_TMPDIR and role resources
unset CUDA_HOME CUDA_PATH
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '/cuda13_home/' | paste -sd:); export PATH
B=${AREAL_BUNDLE:-$H/areal-rlkg-1121}; BUNDLE_SCRIPTS=$B/<BUNDLE_SCRIPTS_DIR>
export RLK_TMPDIR=${RLK_TMPDIR:-/tmp/rlk-$(id -u)}
# shellcheck disable=SC1091
source "$B/activate.sh" >/dev/null
export RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node
mapfile -t N < <(nodes_of "$J"); NA=${N[0]}; NB=${N[1]}
# --- cluster CPU configuration
scontrol show config | grep -E 'TaskPlugin|TaskPluginParam|SelectTypeParameters|ProctrackType' > "$R/slurm-config.txt"
scontrol show job "$J" | grep -E 'CPUs/Task|TRES' > "$R/job-cpus-tres.txt"
busy=$(squeue -h -s -j "$J" -o '%i' | grep -v '\.batch$' | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: areal R1: job has $busy other steps"; exit 1; }

REC='echo "host=$(hostname -s | md5sum | cut -c1-6) date=$(date -u +%FT%TZ)"; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/self/status; echo "nproc $(nproc)"'
my_steps() { squeue -h -s -j "$J" -o '%i|%j' | awk -F'|' '$2 ~ /^areal_rc_/ {print $1}'; }
stop_mine() { local s; for s in $(my_steps); do echo "$s" >> "$R/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(my_steps)" ] && return 0; sleep 5; done; log "areal R1: own steps still alive"; }

log "areal R1 start (top-level steps, no -c)"
RAY_NODE_RESOURCES='{"rlk_actor_node": 1}' setsid nohup srun --jobid="$J" --overlap -w "$NA" --ntasks=1 -J areal_rc_head \
  bash -c "{ $REC; } > '$R/step-head.txt' 2>&1; exec bash '$BUNDLE_SCRIPTS/start_ray.sh' head" > "$R/logs/ray_head.log" 2>&1 &
HIP=""; for _ in $(seq 1 40); do
  grep -q 'already running' "$R/logs/ray_head.log" 2>/dev/null && { log "STOP: areal R1: a Ray cluster is already running"; stop_mine; exit 1; }
  HIP=$(grep -oE 'RAY_ADDRESS=[0-9.]+:' "$R/logs/ray_head.log" 2>/dev/null | head -1 | sed 's/RAY_ADDRESS=//;s/:$//')
  [ -n "$HIP" ] && break; sleep 5
done
[ -n "$HIP" ] || { log "STOP: areal R1: no head address"; stop_mine; exit 1; }
RAY_NODE_RESOURCES= setsid nohup srun --jobid="$J" --overlap -w "$NB" --ntasks=1 -J areal_rc_worker \
  bash -c "{ $REC; } > '$R/step-worker.txt' 2>&1; exec bash '$BUNDLE_SCRIPTS/start_ray.sh' worker '$HIP'" > "$R/logs/ray_worker.log" 2>&1 &
ok=0
for i in $(seq 1 12); do
  g=$(srun --jobid="$J" --overlap -w "$NA" --ntasks=1 -J areal_rc_probe bash -c \
    "unset \$(env | cut -d= -f1 | grep ^SLURM_); source $B/activate.sh; RAY_ADDRESS=${HIP}:26379 timeout 90 python -c 'import ray; ray.init(); print(ray.cluster_resources().get(\"GPU\")); ray.shutdown()'" 2>/dev/null | tail -1)
  echo "probe=$i gpus=${g:-none}" >> "$R/ray-probe.txt"
  [[ "$g" =~ ^8(\.0)?$ ]] && { ok=1; break; }
  sleep 20
done
[ $ok = 1 ] || { log "STOP: areal R1: Ray not ready with 8 GPUs"; stop_mine; exit 1; }

mkdir -p "$RDIR"
log "areal R1 driver start"
srun --jobid="$J" --overlap -w "$NA" --ntasks=1 -J areal_rc_driver \
  bash -c "{ $REC; } > '$R/step-driver.txt' 2>&1; exec bash '$D/areal_run_verify.sh' '$HIP' '$RDIR' --arms native --steps 4" \
  > "$R/driver.log" 2>&1 &
DRV=$!
t0=$(date +%s); first=""
SNAP='echo "== $(date -u +%FT%TZ) host=$(hostname -s | md5sum | cut -c1-6)"; uptime; echo "-- top 10 by CPU"
ps -eo pid,nlwp,psr,pcpu,comm --sort=-pcpu | head -11
for p in $(pgrep -u "$USER" -f "rpc_server|ray::|vllm|run_trainer|raylet|gcs_server"); do
  [ "$p" = "$$" ] && continue; grep -q "top 10 by CPU" /proc/$p/cmdline 2>/dev/null && continue   # this snapshot
  echo "-- pid $p"; ps -o pid,nlwp,psr,pcpu,args -p "$p" | tail -n +2 | cut -c1-300
  taskset -cp "$p" 2>&1; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/$p/status 2>/dev/null
  echo "OMP_NUM_THREADS=$(tr "\0" "\n" < /proc/$p/environ 2>/dev/null | sed -n "s/^OMP_NUM_THREADS=//p")"
done'
while kill -0 $DRV 2>/dev/null; do
  rows=$(wc -l < "$RDIR/native/stats.jsonl" 2>/dev/null || echo 0)
  [ -z "$first" ] && [ "$rows" -ge 1 ] && { first=$(( $(date +%s) - t0 )); log "areal R1 first stats row after ${first}s"; }
  if [ "$rows" -lt 2 ]; then
    for p in a:$NA b:$NB; do
      srun --jobid="$J" --overlap -w "${p#*:}" --ntasks=1 -J areal_rc_snap bash -c "$SNAP" >> "$R/snap/node-${p%%:*}.txt" 2>&1
    done
  fi
  if [ -z "$first" ] && [ $(( $(date +%s) - t0 )) -gt 3600 ]; then
    log "STOP: areal R1: no stats row after 1 h"; echo "stopped: no stats row after 3600 s" > "$R/STOP.txt"; stop_mine; exit 1
  fi
  sleep 60
done
wait $DRV; drc=$?
python3 - "$RDIR" > "$R/trust.txt" <<'PY'
import json, os, sys
r = sys.argv[1]
try:
    rc = json.load(open(os.path.join(r, "native/run.json"))).get("returncode")
    n = sum(1 for _ in open(os.path.join(r, "native/stats.jsonl")))
    print(f"returncode={rc} stats_lines={n}")
except Exception as e:
    print(f"parse_err={e}")
PY
stop_mine
log "areal R1 done driver_exit=$drc $(cat "$R/trust.txt")"
