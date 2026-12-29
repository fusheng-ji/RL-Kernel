#!/usr/bin/env bash
# One attempt on a fresh Ray cluster, in pilot a's layout: Ray head, driver and the Megatron actor on
# node-a (custom resource rlk_actor_node), vLLM on node-b. Every step is `srun --overlap` named t20_*
# and detached from this shell; only those steps are cancelled. While it runs:
#   - a strict arm (EXPECT=strict) must have zero same-version mismatches on the updates so far;
#   - after T20_PROJECT_AT updates its length is projected against MAX_MINUTES.
# Its own stops write STOP.txt in wording that the queue classifies (gate / limit). To stop a run by
# hand: echo "stopped: <reason>" > runs/<id>/STOP.txt, then cancel its t20_* steps.
# t20_queue.sh calls `full_comparison start` before this script and `finish` after it.
# usage: bash t20_run.sh JOB ROOT RUN_ID MAX_MINUTES strict|observe REF|- [run_arm arguments]
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t20_env.sh"
J=${1:?job}; ROOT=${2:?root}; ID=${3:?run id}; MAXMIN=${4:?max minutes}; EXPECT=${5:?strict|observe}; REF=${6:?reference or -}; shift 6
EXTRA=""; [ $# = 0 ] || EXTRA=$(printf "'%s' " "$@")  # printf without arguments would still print one ''
TREE_ID=$(cat "$T20_TREE/RLK_TREE_ID" 2>/dev/null) || { log "STOP: $ID: no build"; exit 1; }
R=$ROOT/runs/$ID
[ -e "$R" ] && { log "STOP: $R exists"; exit 1; }
mkdir -p "$R/snap" "$R/logs"
printf '%s\n' "id=$ID tree=$TREE_ID expect=$EXPECT ref=$(basename -- "$REF") max=$MAXMIN args=$*" > "$R/run-args.txt"

t19s_clean_launch_shell
mapfile -t N < <(nodes_of "$J"); NA=${N[0]}; NB=${N[1]:-}
CPN=$(job_cpus_per_node "$J"); [ -n "$CPN" ] || { log "STOP: $ID: cannot read NumCPUs/NumNodes (2 nodes expected)"; exit 1; }
busy=$(squeue -h -s -j "$J" -o '%i' | grep -vE '\.(batch|extern|interactive)$' | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: $ID: job has $busy other steps"; exit 1; }
S=(srun "--jobid=$J" --overlap --ntasks=1 -c "$CPN")
early_stop() { log "STOP: $ID: $1"; echo "$1" > "$R/start-failed.txt"; t20_stop "$J" "$R"; exit 1; }

log "$ID start: tree=$TREE_ID cpus/task=$CPN"
RAY_NODE_RESOURCES='{"rlk_actor_node": 1}' setsid nohup "${S[@]}" -w "$NA" -J t20_head \
  bash -c "T19S_ROLE=node-a; { $T19S_REC; } > '$R/step-head.txt' 2>&1; exec bash '$SMOKE/t19s_start_ray.sh' head" > "$R/logs/ray_head.log" 2>&1 < /dev/null &
HEAD_PID=$!; WORKER_PID=
HIP=""; for _ in $(seq 1 40); do
  grep -q 'already running' "$R/logs/ray_head.log" 2>/dev/null && early_stop "a Ray cluster is already running"
  HIP=$(grep -oE 'RAY_ADDRESS=[0-9.]+:' "$R/logs/ray_head.log" 2>/dev/null | head -1 | sed 's/RAY_ADDRESS=//;s/:$//')
  [ -n "$HIP" ] && break; kill -0 "$HEAD_PID" 2>/dev/null || break; sleep "${T20_POLL:-5}"
done
[ -n "$HIP" ] || early_stop "no head address: logs/ray_head.log"
RAY_NODE_RESOURCES='' setsid nohup "${S[@]}" -w "$NB" -J t20_worker \
  bash -c "T19S_ROLE=node-b; { $T19S_REC; } > '$R/step-worker.txt' 2>&1; exec bash '$SMOKE/t19s_start_ray.sh' worker '$HIP'" > "$R/logs/ray_worker.log" 2>&1 < /dev/null &
WORKER_PID=$!

ok=0; dead=""
# A Ray step that has exited (a port in use, for example) does not come back: stop at once.
ray_dead() { kill -0 "$HEAD_PID" 2>/dev/null || { dead=head; return 0; }
  kill -0 "$WORKER_PID" 2>/dev/null || { dead=worker; return 0; }; return 1; }
for i in $(seq 1 8); do
  "${S[@]}" -w "$NA" -J t20_probe bash -c "source '$D/t20_env.sh'; t19s_bundle_env
    RAY_ADDRESS='$HIP:$T19S_RAY_PORT' timeout 360 python '$SMOKE/t19s_probe.py' '$TREE_ID' '$HIP'" \
    > "$R/logs/probe-$i.out" 2>"$R/logs/probe-$i.err" < /dev/null &
  PROBE=$!
  while kill -0 "$PROBE" 2>/dev/null; do ray_dead && break; sleep 2; done
  [ -n "$dead" ] && break
  wait "$PROBE" && ok=1
  tail -n 1 "$R/logs/probe-$i.out" > "$R/probe.json"
  [ $ok = 1 ] && break; sleep "${T20_POLL:-20}"
done
[ -z "$dead" ] || early_stop "Ray $dead exited: logs/ray_$dead.log"
[ $ok = 1 ] || early_stop "probe failed (8 GPUs, and the pinned imports on both nodes): probe.json"

log "$ID driver start"
setsid nohup "${S[@]}" -w "$NA" -J t20_driver \
  bash -c "T19S_ROLE=node-a; { $T19S_REC; } > '$R/step-driver.txt' 2>&1; exec bash '$D/t20_driver.sh' '$HIP' '$ROOT' '$ID' $EXTRA" \
  > "$R/driver.log" 2>&1 < /dev/null &
DRV=$!
t0=$(date +%s); first=""; gated=0; projected=""; ownstop=none
stats=$R/launch/stats.jsonl
stop_run() { log "STOP: $ID: $1"; echo "stopped: $1" > "$R/STOP.txt"; ownstop=$2; t20_stop "$J" "$R"; }
while kill -0 $DRV 2>/dev/null; do
  rows=0; [ -f "$stats" ] && rows=$(wc -l < "$stats")
  el=$(( $(date +%s) - t0 ))
  if [ -z "$first" ] && [ "$rows" -ge 1 ]; then first=$el; log "$ID first update after ${first}s"; fi
  if [ "$EXPECT" = strict ] && [ "$rows" -gt "$gated" ]; then
    rm -f "$R/consistency-early.json"
    (t19s_bundle_env; python -m "$T20_PKG.consistency_gate" "$R" --expect strict --first-rows "$rows" \
      --out "$R/consistency-early.json") > "$R/logs/consistency-early.log" 2>&1
    if grep -q '"verdict": "FAIL"' "$R/consistency-early.json" 2>/dev/null; then
      stop_run "same-version zero-mismatch gate failed at $rows updates" gate; break
    elif [ -f "$R/consistency-early.json" ]; then gated=$rows
    else log "$ID: the early gate could not run (logs/consistency-early.log); trying again"; fi
  fi
  if [ -z "$projected" ] && [ "$rows" -ge "$T20_PROJECT_AT" ] && [ -f "$R/run_spec.json" ]; then
    projected=$(python3 "$D/t20_project.py" "$stats" "$R/run_spec.json" "$el")
    echo "after $rows updates: projected $projected min for the run (limit $MAXMIN)" > "$R/projection.txt"
    log "$ID $(cat "$R/projection.txt")"
    if [ "${projected:-0}" -gt "$MAXMIN" ]; then stop_run "projected $projected min > $MAXMIN min after $rows updates" limit; break; fi
  fi
  if [ "$rows" -lt 2 ]; then
    for p in "a:$NA" "b:$NB"; do
      "${S[@]}" -w "${p#*:}" -J t20_snap bash -c "T19S_ROLE=node-${p%%:*}; $T19S_SNAP" >> "$R/snap/node-${p%%:*}.txt" 2>&1 < /dev/null
    done
  fi
  if [ -z "$first" ] && [ $el -gt 3600 ]; then stop_run "no stats row after 3600 s" limit; break; fi
  if [ $el -gt $(( MAXMIN * 60 )) ]; then stop_run "longer than $MAXMIN min" limit; break; fi
  sleep "${T20_POLL:-60}"
done
wait $DRV; drc=$?
echo "driver_exit=$drc first_update_s=${first:-none}" > "$R/driver-exit.txt"
t20_stop "$J" "$R" || true

(t19s_bundle_env; cd "$R" || exit 1
  python "$D/t20_after.py" "$R" "$REF" "$ownstop"
  python "$D/t20_check.py" "$R" "$REF" "$T20_OUT/pins.json") > "$R/logs/after.log" 2>&1
log "$ID ended: driver_exit=$drc $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["verdict"], d["problems"])' "$R/check.json" 2>/dev/null || echo "no verdict, see logs/after.log")"
exit 0
