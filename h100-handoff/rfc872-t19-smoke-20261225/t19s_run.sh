#!/usr/bin/env bash
# One arm on a fresh Ray cluster, in pilot a's layout: Ray head, driver and the Megatron actor on
# node-a (custom resource rlk_actor_node), vLLM on node-b. Every step is a top-level
# `srun --overlap` step named t19s_*, and only those are cancelled.
# usage (login shell): bash t19s_run.sh JOB B0|B1|B2|B1-nocache [MAX_MINUTES]
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19s_env.sh"
J=${1:?job}; ARM=${2:?arm}; MAXMIN=${3:-$T19S_CAP_MIN}
t19s_arm_args "$ARM" || exit 2
TREE_ID=$(cat "$T19S_TREE/RLK_TREE_ID" 2>/dev/null) || { echo "run t19s_build.sh first" >&2; exit 2; }
tail -1 "$T19S_OUT/prepare/prepare.log" 2>/dev/null | grep -q "PREPARE OK" || { echo "run t19s_prepare.sh first" >&2; exit 2; }
R=$T19S_OUT/runs/$ARM
[ -e "$R" ] && { log "STOP: $R exists"; exit 1; }
mkdir -p "$R/snap" "$R/logs"
printf '%s\n' "arm=$ARM tree=$TREE_ID args=${T19S_ARGS[*]}" > "$R/run-args.txt"

t19s_clean_launch_shell
mapfile -t N < <(nodes_of "$J"); NA=${N[0]}; NB=${N[1]:-}
CPN=$(job_cpus_per_node "$J"); [ -n "$CPN" ] || { log "STOP: cannot read NumCPUs/NumNodes (2 nodes expected)"; exit 1; }
busy=$(squeue -h -s -j "$J" -o '%i' | grep -vE '\.(batch|extern|interactive)$' | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: $ARM: job has $busy other steps"; exit 1; }
S=(srun "--jobid=$J" --overlap --ntasks=1 -c "$CPN")
stop_run() { log "STOP: $ARM: $1"; echo "stopped: $1" > "$R/STOP.txt"; t19s_stop "$J" "$R"; }

log "$ARM start: tree=$TREE_ID cpus/task=$CPN max=${MAXMIN}min"
RAY_NODE_RESOURCES='{"rlk_actor_node": 1}' setsid nohup "${S[@]}" -w "$NA" -J t19s_head \
  bash -c "T19S_ROLE=node-a; { $T19S_REC; } > '$R/step-head.txt' 2>&1; exec bash '$D/t19s_start_ray.sh' head" > "$R/logs/ray_head.log" 2>&1 &
HEAD_PID=$!; WORKER_PID=
HIP=""; for _ in $(seq 1 40); do
  grep -q 'already running' "$R/logs/ray_head.log" 2>/dev/null && { stop_run "a Ray cluster is already running"; exit 1; }
  HIP=$(grep -oE 'RAY_ADDRESS=[0-9.]+:' "$R/logs/ray_head.log" 2>/dev/null | head -1 | sed 's/RAY_ADDRESS=//;s/:$//')
  [ -n "$HIP" ] && break; kill -0 "$HEAD_PID" 2>/dev/null || break; sleep "${T19S_POLL:-5}"
done
[ -n "$HIP" ] || { stop_run "no head address: logs/ray_head.log"; exit 1; }
RAY_NODE_RESOURCES='' setsid nohup "${S[@]}" -w "$NB" -J t19s_worker \
  bash -c "T19S_ROLE=node-b; { $T19S_REC; } > '$R/step-worker.txt' 2>&1; exec bash '$D/t19s_start_ray.sh' worker '$HIP'" > "$R/logs/ray_worker.log" 2>&1 &
WORKER_PID=$!

ok=0; dead=""
# A Ray step that has exited (a port in use, for example) does not come back: stop at once.
ray_dead() { kill -0 "$HEAD_PID" 2>/dev/null || { dead=head; return 0; }
  kill -0 "$WORKER_PID" 2>/dev/null || { dead=worker; return 0; }; return 1; }
for i in $(seq 1 8); do
  "${S[@]}" -w "$NA" -J t19s_probe bash -c "source '$D/t19s_env.sh'; t19s_bundle_env
    RAY_ADDRESS='$HIP:$T19S_RAY_PORT' timeout 360 python '$D/t19s_probe.py' '$TREE_ID' '$HIP'" \
    > "$R/logs/probe-$i.out" 2>"$R/logs/probe-$i.err" < /dev/null &
  PROBE=$!
  while kill -0 "$PROBE" 2>/dev/null; do ray_dead && break; sleep 2; done
  [ -n "$dead" ] && break
  wait "$PROBE" && ok=1
  tail -n 1 "$R/logs/probe-$i.out" > "$R/probe.json"
  [ $ok = 1 ] && break; sleep "${T19S_POLL:-20}"
done
[ -z "$dead" ] || { stop_run "Ray $dead exited: logs/ray_$dead.log"; exit 1; }
[ $ok = 1 ] || { stop_run "probe failed (8 GPUs, and the pinned imports on both nodes): probe.json"; exit 1; }

log "$ARM driver start"
"${S[@]}" -w "$NA" -J t19s_driver \
  bash -c "T19S_ROLE=node-a; { $T19S_REC; } > '$R/step-driver.txt' 2>&1; exec bash '$D/t19s_driver.sh' '$HIP' '$ARM'" \
  > "$R/driver.log" 2>&1 &
DRV=$!
t0=$(date +%s); first=""; stats=$R/launch/stats.jsonl
while kill -0 $DRV 2>/dev/null; do
  rows=0; [ -f "$stats" ] && rows=$(wc -l < "$stats")
  el=$(( $(date +%s) - t0 ))
  if [ -z "$first" ] && [ "$rows" -ge 1 ]; then first=$el; log "$ARM first update after ${first}s"; fi
  if [ "$rows" -lt "$T19S_SNAP_UPDATES" ]; then
    for p in "a:$NA" "b:$NB"; do
      "${S[@]}" -w "${p#*:}" -J t19s_snap bash -c "T19S_ROLE=node-${p%%:*}; $T19S_SNAP" >> "$R/snap/node-${p%%:*}.txt" 2>&1
    done
  fi
  if [ $el -gt $(( MAXMIN * 60 )) ]; then stop_run "longer than $MAXMIN min"; break; fi
  sleep "${T19S_POLL:-30}"
done
wait $DRV; drc=$?
echo "driver_exit=$drc first_update_s=${first:-none}" > "$R/driver-exit.txt"
t19s_stop "$J" "$R" || true

# Verdict from the artefacts, also for a stopped run.
export T19S_STOPPED=0; [ -f "$R/STOP.txt" ] && T19S_STOPPED=1
( t19s_bundle_env; cd "$R" || exit 1
  if [ "$T19S_STOPPED" = 1 ] && [ -f launch/run.json ]; then
    python -c '
import json
d = json.load(open("launch/run.json"))
if d.get("status") == "running":
    d["status"] = "timeout"; json.dump(d, open("launch/run.json", "w"), indent=2, sort_keys=True)'
  fi
  python -m "$T19S_PKG.capture" "$R"
  python -m "$T19S_PKG.consistency_gate" "$R"
  [ "$ARM" = B0 ] || python "$D/t19s_match.py" "$T19S_OUT/runs/B0" "$R"
) >> "$R/driver.log" 2>&1
( t19s_bundle_env; python "$D/t19s_check.py" "$R" ) > "$R/logs/check.log" 2>&1; crc=$?
log "$ARM done driver_exit=$drc $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["verdict"], d["problems"])' "$R/check.json" 2>/dev/null || echo "no verdict, see logs/check.log")"
exit $crc
