#!/usr/bin/env bash
# One training run of the t17 package, in the joint re-run's layout:
#   - a fresh Ray cluster: head on node-a, worker on node-b, both with the t17 tree first on PYTHONPATH;
#   - the Megatron actor pinned to node-a (custom resource rlk_actor_node), vLLM on node-b;
#   - Ray, probe, driver and snapshot steps are top-level `srun --overlap` steps with the job's full
#     CPUs per node, started from this (login) shell; the driver runs from the run directory;
#   - snapshots of both nodes every 60 s until stats.jsonl has 2 rows; role labels only.
# usage (login shell, no SLURM_* step variables): bash t17_run.sh JOB RUN_ID MAX_MINUTES <run_arm args>
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t17_env.sh"
J=${1:?job}; ID=${2:?run id}; MAXMIN=${3:?max minutes}; shift 3
TREE_ID=$(cat "$T17_TREE/RLK_TREE_ID" 2>/dev/null) || { echo "run t17_build.sh first" >&2; exit 2; }
[ -f "$T17_OUT/pins.json" ] || { echo "run t17_prepare.sh first (pins.json)" >&2; exit 2; }
R=$T17_OUT/runs/$ID
[ -e "$R" ] && { log "STOP: $R exists"; exit 1; }
mkdir -p "$R/snap" "$R/logs"
printf '%s\n' "id=$ID tree=$TREE_ID args=$*" > "$R/run-args.txt"

t17_clean_launch_shell
mapfile -t N < <(nodes_of "$J"); NA=${N[0]}; NB=${N[1]}
CPN=$(job_cpus_per_node "$J"); [ -n "$CPN" ] || { log "STOP: cannot read NumCPUs/NumNodes (2 nodes expected)"; exit 1; }
{ scontrol show job "$J" | grep -oE 'NumNodes=[0-9]+|NumCPUs=[0-9]+|CPUs/Task=[0-9]+|TRES=[^ ]+'; echo "cpus_per_node_used=$CPN"; } > "$R/job-cpus-tres.txt"
busy=$(squeue -h -s -j "$J" -o '%i' | grep -vE '\.(batch|extern)$' | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: $ID: job has $busy other steps"; exit 1; }
S="srun --jobid=$J --overlap --ntasks=1 -c $CPN"

log "$ID start: tree=$TREE_ID cpus/task=$CPN max=${MAXMIN}min args=$*"
RAY_NODE_RESOURCES='{"rlk_actor_node": 1}' setsid nohup $S -w "$NA" -J t17_head \
  bash -c "T17_ROLE=node-a; { $T17_REC; } > '$R/step-head.txt' 2>&1; exec bash '$D/t17_start_ray.sh' head" > "$R/logs/ray_head.log" 2>&1 &
HIP=""; for _ in $(seq 1 40); do
  grep -q 'already running' "$R/logs/ray_head.log" 2>/dev/null && { log "STOP: $ID: a Ray cluster is already running"; t17_stop "$J" "$R"; exit 1; }
  HIP=$(grep -oE 'RAY_ADDRESS=[0-9.]+:' "$R/logs/ray_head.log" 2>/dev/null | head -1 | sed 's/RAY_ADDRESS=//;s/:$//')
  [ -n "$HIP" ] && break; sleep 5
done
[ -n "$HIP" ] || { log "STOP: $ID: no head address"; t17_stop "$J" "$R"; exit 1; }
RAY_NODE_RESOURCES='' setsid nohup $S -w "$NB" -J t17_worker \
  bash -c "T17_ROLE=node-b; { $T17_REC; } > '$R/step-worker.txt' 2>&1; exec bash '$D/t17_start_ray.sh' worker '$HIP'" > "$R/logs/ray_worker.log" 2>&1 &

ok=0
for i in $(seq 1 12); do
  $S -w "$NA" -J t17_probe bash -c "source '$D/t17_env.sh'; t17_bundle_env; export PYTHONPATH='$T17_TREE'
    RAY_ADDRESS='$HIP:$T17_RAY_PORT' timeout 360 python '$D/t17_probe.py' '$TREE_ID' '$HIP'" \
    > "$R/probe-$i.json" 2>"$R/logs/probe-$i.err"
  if [ $? = 0 ]; then tail -n 1 "$R/probe-$i.json" > "$R/probe.json"; ok=1; break; fi
  sleep 20
done
[ $ok = 1 ] || { log "STOP: $ID: probe failed (8 GPUs, $TREE_ID with _C on both nodes)"; t17_stop "$J" "$R"; exit 1; }

log "$ID driver start"
$S -w "$NA" -J t17_driver \
  bash -c "T17_ROLE=node-a; { $T17_REC; } > '$R/step-driver.txt' 2>&1; exec bash '$D/t17_driver.sh' '$HIP' '$ID' $(printf "'%s' " "$@")" \
  > "$R/driver.log" 2>&1 &
DRV=$!
t0=$(date +%s); first=""
stats=$R/launch/stats.jsonl
while kill -0 $DRV 2>/dev/null; do
  rows=$(wc -l < "$stats" 2>/dev/null || echo 0)
  if [ -z "$first" ] && [ "$rows" -ge 1 ]; then
    first=$(( $(date +%s) - t0 )); log "$ID first stats row after ${first}s"
    # Native arms: by the first step every actor rank has built its model and called RoPE once.
    # Stop early instead of spending hours on a run whose fusion is not on.
    if grep -q '"numerics": "native"' "$R/arm.json" 2>/dev/null; then
      maxc() { grep -rcE "$1" "$R/launch" --include='*.log' 2>/dev/null | cut -d: -f2 | sort -n | tail -1; }
      nthd=$(maxc 'native RoPE first call: path=fused_thd'); nthd=${nthd:-0}
      nchk=$(maxc 'apply_rope_fusion=True, TE fused THD rope available'); nchk=${nchk:-0}
      nbad=$(maxc 'native RoPE first call: path=(unfused|fused_bshd)'); nbad=${nbad:-0}
      echo "at first stats row: fused_thd=$nthd te_thd_check=$nchk other_path=$nbad" > "$R/fusion-early.txt"
      if [ "$nthd" -lt 4 ] || [ "$nchk" -lt 4 ] || [ "$nbad" -gt 0 ]; then
        log "STOP: $ID: fused RoPE not confirmed on all actor ranks ($(cat "$R/fusion-early.txt"))"
        t17_stop "$J" "$R"; exit 1
      fi
    fi
  fi
  if [ "$rows" -lt 2 ]; then
    for p in a:$NA b:$NB; do
      $S -w "${p#*:}" -J t17_snap bash -c "T17_ROLE=node-${p%%:*}; $T17_SNAP" >> "$R/snap/node-${p%%:*}.txt" 2>&1
    done
  fi
  el=$(( $(date +%s) - t0 ))
  if [ -z "$first" ] && [ $el -gt 3600 ]; then
    log "STOP: $ID: no stats row after 1 h"; echo "stopped: no stats row after 3600 s" > "$R/STOP.txt"; t17_stop "$J" "$R"; break
  fi
  if [ $el -gt $(( MAXMIN * 60 )) ]; then
    log "STOP: $ID: longer than $MAXMIN min"; echo "stopped: over $MAXMIN min" > "$R/STOP.txt"; t17_stop "$J" "$R"; break
  fi
  sleep 60
done
wait $DRV; drc=$?
echo "driver_exit=$drc first_stats_row_s=${first:-none}" > "$R/driver-exit.txt"
t17_stop "$J" "$R"
# A stopped run is still captured (status timeout/incomplete) so it stays in the report.
if [ -f "$R/STOP.txt" ] && [ -f "$R/launch/run.json" ]; then
  python3 - "$R/launch/run.json" <<'PY'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
if d.get("status") == "running":
    d["status"] = "timeout"; json.dump(d, open(p, "w"), indent=2, sort_keys=True)
PY
fi
(t17_bundle_env; python -m "$T17_PKG.capture" "$R") >> "$R/driver.log" 2>&1
python3 "$D/t17_check.py" "$R" > "$R/check.json"; crc=$?
log "$ID done driver_exit=$drc check_exit=$crc $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["verdict"], d.get("problems"))' "$R/check.json")"
exit $crc
