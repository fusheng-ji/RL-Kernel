#!/usr/bin/env bash
# One B1 training run in task 17's layout (as t17_run.sh, with the t18 tree):
#   - a fresh Ray cluster: head on node-a, worker on node-b, the t18 tree first on PYTHONPATH;
#   - the Megatron actor pinned to node-a (custom resource rlk_actor_node), vLLM on node-b;
#   - Ray, probe, driver and snapshot steps are top-level `srun --overlap` steps named t18_*;
#   - snapshots of both nodes every 60 s until stats.jsonl has 2 rows; role labels only;
#   - while it runs: the strict zero-mismatch gate on the updates so far (stop at the first
#     failure) and, after PROJECT_AT updates, a projection of the full run against MAX_MINUTES;
#   - afterwards: capture, the gate and the matched check on the final artefacts, t18_check.py.
# usage (login shell, no SLURM_* step variables): bash t18_run.sh JOB RUN_ID MAX_MINUTES REF <run_arm args>
#   REF = the B0 run directory B1 is matched against, or - (B0's plan, when B0 has not run)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t18_env.sh"
J=${1:?job}; ID=${2:?run id}; MAXMIN=${3:?max minutes}; REF=${4:?reference run dir or -}; shift 4
PROJECT_AT=${T18_PROJECT_AT:-20}
TREE_ID=$(cat "$T18_TREE/RLK_TREE_ID" 2>/dev/null) || { echo "run t18_build.sh first" >&2; exit 2; }
[ -f "$T18_OUT/pins.json" ] || { echo "run t18_prepare.sh first (pins.json)" >&2; exit 2; }
R=$T18_OUT/runs/$ID
[ -e "$R" ] && { log "STOP: $R exists"; exit 1; }
mkdir -p "$R/snap" "$R/logs"
printf '%s\n' "id=$ID tree=$TREE_ID ref=$(basename "$REF") args=$*" > "$R/run-args.txt"

t17_clean_launch_shell
mapfile -t N < <(nodes_of "$J"); NA=${N[0]}; NB=${N[1]}
CPN=$(job_cpus_per_node "$J"); [ -n "$CPN" ] || { log "STOP: cannot read NumCPUs/NumNodes (2 nodes expected)"; exit 1; }
{ scontrol show job "$J" | grep -oE 'NumNodes=[0-9]+|NumCPUs=[0-9]+|CPUs/Task=[0-9]+|TRES=[^ ]+'; echo "cpus_per_node_used=$CPN"; } > "$R/job-cpus-tres.txt"
busy=$(squeue -h -s -j "$J" -o '%i' | grep -vE '\.(batch|extern)$' | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: $ID: job has $busy other steps"; exit 1; }
S="srun --jobid=$J --overlap --ntasks=1 -c $CPN"

log "$ID start: tree=$TREE_ID cpus/task=$CPN max=${MAXMIN}min ref=$(basename "$REF") args=$*"
RAY_NODE_RESOURCES='{"rlk_actor_node": 1}' setsid nohup $S -w "$NA" -J t18_head \
  bash -c "T17_ROLE=node-a; { $T17_REC; } > '$R/step-head.txt' 2>&1; exec bash '$D/t18_start_ray.sh' head" > "$R/logs/ray_head.log" 2>&1 &
HIP=""; for _ in $(seq 1 40); do
  grep -q 'already running' "$R/logs/ray_head.log" 2>/dev/null && { log "STOP: $ID: a Ray cluster is already running"; t18_stop "$J" "$R"; exit 1; }
  HIP=$(grep -oE 'RAY_ADDRESS=[0-9.]+:' "$R/logs/ray_head.log" 2>/dev/null | head -1 | sed 's/RAY_ADDRESS=//;s/:$//')
  [ -n "$HIP" ] && break; sleep 5
done
[ -n "$HIP" ] || { log "STOP: $ID: no head address"; t18_stop "$J" "$R"; exit 1; }
RAY_NODE_RESOURCES='' setsid nohup $S -w "$NB" -J t18_worker \
  bash -c "T17_ROLE=node-b; { $T17_REC; } > '$R/step-worker.txt' 2>&1; exec bash '$D/t18_start_ray.sh' worker '$HIP'" > "$R/logs/ray_worker.log" 2>&1 &

ok=0
for i in $(seq 1 12); do
  $S -w "$NA" -J t18_probe bash -c "source '$D/t18_env.sh'; t18_bundle_env; export PYTHONPATH='$T18_TREE'
    RAY_ADDRESS='$HIP:$T18_RAY_PORT' timeout 360 python '$T17_PKG_DIR/t17_probe.py' '$TREE_ID' '$HIP'" \
    > "$R/probe-$i.json" 2>"$R/logs/probe-$i.err"
  if [ $? = 0 ]; then tail -n 1 "$R/probe-$i.json" > "$R/probe.json"; ok=1; break; fi
  sleep 20
done
[ $ok = 1 ] || { log "STOP: $ID: probe failed (8 GPUs, $TREE_ID with _C on both nodes)"; t18_stop "$J" "$R"; exit 1; }

log "$ID driver start"
$S -w "$NA" -J t18_driver \
  bash -c "T17_ROLE=node-a; { $T17_REC; } > '$R/step-driver.txt' 2>&1; exec bash '$D/t18_driver.sh' '$HIP' '$ID' '$REF' $(printf "'%s' " "$@")" \
  > "$R/driver.log" 2>&1 &
DRV=$!
t0=$(date +%s); first=""; gated=0; projected=""
stats=$R/launch/stats.jsonl
stop_run() { log "STOP: $ID: $1"; echo "stopped: $1" > "$R/STOP.txt"; t18_stop "$J" "$R"; }
while kill -0 $DRV 2>/dev/null; do
  rows=$(wc -l < "$stats" 2>/dev/null || echo 0)
  if [ -z "$first" ] && [ "$rows" -ge 1 ]; then first=$(( $(date +%s) - t0 )); log "$ID first stats row after ${first}s"; fi
  # Strict contract: a same-version mismatch at any update ends the run; no hours on a broken route.
  if [ "$rows" -gt "$gated" ]; then
    rm -f "$R/consistency-early.json"
    (t18_bundle_env; python -m "$T17_PKG.consistency_gate" "$R" --expect strict --first-rows "$rows" \
      --out "$R/consistency-early.json") > "$R/logs/consistency-early.log" 2>&1
    if grep -q '"verdict": "FAIL"' "$R/consistency-early.json" 2>/dev/null; then
      stop_run "same-version zero-mismatch gate failed at $rows updates ($(tail -1 "$R/logs/consistency-early.log"))"; break
    elif [ -f "$R/consistency-early.json" ]; then gated=$rows
    else log "$ID: early gate could not run (logs/consistency-early.log); retrying next minute"; fi
  fi
  if [ -z "$projected" ] && [ "$rows" -ge "$PROJECT_AT" ] && [ -f "$R/run_spec.json" ]; then
    projected=$(python3 "$D/t18_project.py" running "$stats" "$R/run_spec.json" "$(( $(date +%s) - t0 ))")
    echo "after $rows updates: projected $projected min for the run (limit $MAXMIN)" | tee "$R/projection.txt"
    if [ "$projected" -gt "$MAXMIN" ]; then stop_run "projected $projected min > $MAXMIN min after $rows updates"; break; fi
  fi
  if [ "$rows" -lt 2 ]; then
    for p in a:$NA b:$NB; do
      $S -w "${p#*:}" -J t18_snap bash -c "T17_ROLE=node-${p%%:*}; $T18_SNAP" >> "$R/snap/node-${p%%:*}.txt" 2>&1
    done
  fi
  el=$(( $(date +%s) - t0 ))
  if [ -z "$first" ] && [ $el -gt 3600 ]; then stop_run "no stats row after 3600 s"; break; fi
  if [ $el -gt $(( MAXMIN * 60 )) ]; then stop_run "longer than $MAXMIN min"; break; fi
  sleep 60
done
wait $DRV; drc=$?
echo "driver_exit=$drc first_stats_row_s=${first:-none}" > "$R/driver-exit.txt"
t18_stop "$J" "$R"
if [ -f "$R/STOP.txt" ] && [ -f "$R/launch/run.json" ]; then
  python3 - "$R/launch/run.json" <<'PY'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
if d.get("status") == "running":
    d["status"] = "timeout"; json.dump(d, open(p, "w"), indent=2, sort_keys=True)
PY
fi
# Final artefacts, also for a stopped run (pilot_a writes them only when run_arm returns).
allow=(); for k in "${T18_ALLOWED_REVISION_KEYS[@]}"; do allow+=(--allow-revision-key "$k"); done
(t18_bundle_env
 python -m "$T17_PKG.capture" "$R"
 python -m "$T17_PKG.consistency_gate" "$R" --expect strict
 if [ "$REF" != - ]; then
   python -m "$T17_PKG.matching" --reference "$REF" --candidate "$R" --reference-tree "$T17_TREE" \
     --candidate-tree "$T18_TREE" "${allow[@]}"
 fi) >> "$R/driver.log" 2>&1
python3 "$D/t18_check.py" "$R" "$REF" > "$R/check.json"; crc=$?
log "$ID done driver_exit=$drc check_exit=$crc $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["verdict"], d.get("problems"))' "$R/check.json")"
exit $crc
