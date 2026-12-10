#!/usr/bin/env bash
# One run of the task-23 heterogeneous-TP probe, in the layout of the 2026-11-29 joint re-run:
#   - a fresh Ray cluster: head on node-a, worker on node-b, both with RR_TREE first on PYTHONPATH;
#   - the custom resource rlk_actor_node on the node chosen by ACTOR_NODE (head = node-a, worker = node-b),
#     so the Megatron actor lands there and vLLM on the other node;
#   - Ray head, worker, driver, probe and snapshot steps are top-level `srun --overlap` steps with the
#     job's full CPUs per node (-c NumCPUs/NumNodes), started from this (login) shell;
#   - the driver runs from the run directory, CUDA_HOME is not exported;
#   - snapshots of both nodes every 60 s from the driver start until stats.jsonl has 2 rows.
# EXPECT is what rr_check.py compares the consistency result with: clean | mixed | diverge | record.
# usage (login shell, no SLURM_* variables): bash rr_run.sh JOB RUN_ID EXPECT head|worker <verify args>
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
J=${1:?job}; ID=${2:?run id}; EXPECT=${3:?clean|mixed|diverge|record}; ACTOR_NODE=${4:?head|worker}; shift 4
TREE=$RR_TREE
case $EXPECT in clean|mixed|diverge|record) ;; *) echo "bad EXPECT" >&2; exit 2 ;; esac
case $ACTOR_NODE in head|worker) ;; *) echo "bad ACTOR_NODE" >&2; exit 2 ;; esac
TREE_ID=$(cat "$TREE/RLK_TREE_ID" 2>/dev/null) || { echo "run rr_build.sh first" >&2; exit 2; }
R=$RR_OUT/runs/$ID; RDIR=$R/run
[ -e "$R" ] && { log "STOP: $R exists"; exit 1; }
mkdir -p "$R/snap" "$R/logs"
printf '%s\n' "id=$ID tree=$TREE_ID expect=$EXPECT actor_node=$ACTOR_NODE args=$*" > "$R/run-args.txt"

env | grep ^SLURM_ | sort > "$R/launch-shell-slurm-env-before.txt"
rr_clean_launch_shell
env | grep ^SLURM_ | sort > "$R/launch-shell-slurm-env-after.txt"
mapfile -t N < <(nodes_of "$J"); NA=${N[0]}; NB=${N[1]}
CPN=$(job_cpus_per_node "$J"); [ -n "$CPN" ] || { log "STOP: cannot read NumCPUs/NumNodes (2 nodes expected)"; exit 1; }
{ scontrol show job "$J" | grep -E 'NumNodes|NumCPUs|CPUs/Task|TRES'; echo "cpus_per_node_used=$CPN"; } > "$R/job-cpus-tres.txt"
busy=$(squeue -h -s -j "$J" -o '%i' | grep -vE '\.(batch|extern)$' | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: $ID: job has $busy other steps"; exit 1; }
S="srun --jobid=$J --overlap --ntasks=1 -c $CPN"

# FA4 CuTe cache state on both nodes before the run.
for p in a:$NA b:$NB; do
  $S -w "${p#*:}" -J rr_cache bash -c "echo node-${p%%:*} files=\$(find '$RR_FA4_CACHE' -type f 2>/dev/null | wc -l)"
done > "$R/fa4-cache-before.txt" 2>&1

res_head=""; res_worker=""
[ "$ACTOR_NODE" = head ] && res_head='{"rlk_actor_node": 1}' || res_worker='{"rlk_actor_node": 1}'
log "$ID start: tree=$TREE_ID actor_node=$ACTOR_NODE cpus/task=$CPN"
RAY_NODE_RESOURCES=$res_head setsid nohup $S -w "$NA" -J rr_head \
  bash -c "{ $RR_REC; } > '$R/step-head.txt' 2>&1; exec bash '$D/rr_start_ray.sh' '$TREE' head" > "$R/logs/ray_head.log" 2>&1 &
HIP=""; for _ in $(seq 1 40); do
  grep -q 'already running' "$R/logs/ray_head.log" 2>/dev/null && { log "STOP: $ID: a Ray cluster is already running"; rr_stop "$J" "$R"; exit 1; }
  HIP=$(grep -oE 'RAY_ADDRESS=[0-9.]+:' "$R/logs/ray_head.log" 2>/dev/null | head -1 | sed 's/RAY_ADDRESS=//;s/:$//')
  [ -n "$HIP" ] && break; sleep 5
done
[ -n "$HIP" ] || { log "STOP: $ID: no head address"; rr_stop "$J" "$R"; exit 1; }
RAY_NODE_RESOURCES=$res_worker setsid nohup $S -w "$NB" -J rr_worker \
  bash -c "{ $RR_REC; } > '$R/step-worker.txt' 2>&1; exec bash '$D/rr_start_ray.sh' '$TREE' worker '$HIP'" > "$R/logs/ray_worker.log" 2>&1 &

ok=0
for i in $(seq 1 12); do
  $S -w "$NA" -J rr_probe bash -c "
    for v in \$(env | cut -d= -f1 | grep ^SLURM_); do unset \$v; done; unset CUDA_HOME CUDA_PATH
    source '$RR_BUNDLE_SCRIPTS/cluster_env.sh' >/dev/null; source '$AREAL_BUNDLE/activate.sh' >/dev/null
    export PYTHONPATH='$TREE'; RAY_ADDRESS='$HIP:$RR_RAY_PORT' timeout 360 python '$D/rr_probe.py' '$TREE_ID'" \
    > "$R/probe-$i.json" 2>"$R/logs/probe-$i.err"
  if [ $? = 0 ]; then tail -n 1 "$R/probe-$i.json" > "$R/probe.json"; ok=1; break; fi
  sleep 20
done
[ $ok = 1 ] || { log "STOP: $ID: probe failed (8 GPUs and $TREE_ID on both nodes); see probe-*.json"; rr_stop "$J" "$R"; exit 1; }

mkdir -p "$RDIR"
log "$ID driver start"
$S -w "$NA" -J rr_driver \
  bash -c "{ $RR_REC; } > '$R/step-driver.txt' 2>&1; exec bash '$D/rr_verify.sh' '$TREE' '$HIP' '$RDIR' $(printf "'%s' " "$@")" \
  > "$R/driver.log" 2>&1 &
DRV=$!
# Fail fast instead of waiting for RR_RUN_MAX: a CUDA OOM in any run log (AReaL's Ray scheduler re-sends
# a failed engine call, so after an OOM the actors re-enter the step and can block in a collective
# with no output; 2026-12-09 A2), or no new stats row for RR_STALL_S once the first row is in.
# rr_queue.sh sets RR_RUN_MAX per run from its estimate.
RUN_MAX=${RR_RUN_MAX:-7200}; STALL=${RR_STALL_S:-1500}; FIRST_MAX=$(( RUN_MAX < 3600 ? RUN_MAX : 3600 ))
FATAL_RE='CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError: CUDA'
t0=$(date +%s); first=""; arm_dir=""; last_rows=0; last_row_t=$t0; fatal_t=""; stop_reason=""
while kill -0 $DRV 2>/dev/null; do
  [ -z "$arm_dir" ] && arm_dir=$(ls -d "$RDIR"/native "$RDIR"/rlkernel 2>/dev/null | head -1)
  rows=0; [ -n "$arm_dir" ] && rows=$( { wc -l < "$arm_dir/stats.jsonl"; } 2>/dev/null || echo 0)
  if [ -z "$first" ] && [ "$rows" -ge 1 ]; then
    first=$(( $(date +%s) - t0 )); log "$ID first stats row after ${first}s"
    # Fused-RoPE runs: by the first step every actor rank has built its model and called RoPE once.
    # Stop early instead of timing a run whose fusion is not on.
    if [[ " $* " == *" --native-rope-fusion "* ]]; then
      # Each actor rank logs once per file (actor.log and merged.log both carry all ranks), so the
      # largest per-file count is the number of ranks seen.
      maxc() { grep -rcE "$1" "$RDIR" --include='*.log' 2>/dev/null | cut -d: -f2 | sort -n | tail -1; }
      nthd=$(maxc 'native RoPE first call: path=fused_thd'); nthd=${nthd:-0}
      nchk=$(maxc 'apply_rope_fusion=True, TE fused THD rope available'); nchk=${nchk:-0}
      nbad=$(maxc 'native RoPE first call: path=(unfused|fused_bshd)'); nbad=${nbad:-0}
      echo "at first stats row: fused_thd=$nthd te_thd_check=$nchk other_path=$nbad" > "$R/fusion-early.txt"
      if [ "$nthd" -lt 4 ] || [ "$nchk" -lt 4 ] || [ "$nbad" -gt 0 ]; then
        log "STOP: $ID: fused RoPE not confirmed on all actor ranks ($(cat "$R/fusion-early.txt"))"
        rr_stop "$J" "$R"; exit 1
      fi
    fi
  fi
  if [ "$rows" -lt 2 ]; then
    for p in a:$NA b:$NB; do
      $S -w "${p#*:}" -J rr_snap bash -c "$RR_SNAP" >> "$R/snap/node-${p%%:*}.txt" 2>&1
    done
  fi
  now=$(date +%s); el=$(( now - t0 ))
  [ "$rows" -gt "$last_rows" ] && { last_rows=$rows; last_row_t=$now; }
  if [ -z "$fatal_t" ] && grep -rqE "$FATAL_RE" "$RDIR" --include='*.log' 2>/dev/null; then
    fatal_t=$now
    grep -rhE "$FATAL_RE" "$RDIR" --include='*.log' 2>/dev/null | cut -c1-300 | head -8 > "$R/fatal-lines.txt"
    log "$ID: CUDA OOM in the run logs (fatal-lines.txt); stopping in 120 s unless the trainer exits"
  fi
  if [ -n "$fatal_t" ] && [ $(( now - fatal_t )) -ge 120 ]; then
    stop_reason="stopped: CUDA OOM in the run logs, trainer still alive 120 s later"
  elif [ -z "$first" ] && [ $el -gt $FIRST_MAX ]; then
    stop_reason="stopped: no stats row after $FIRST_MAX s"
  elif [ -n "$first" ] && [ $(( now - last_row_t )) -gt "$STALL" ]; then
    stop_reason="stopped: no new stats row for $STALL s after row $last_rows"
  elif [ $el -gt "$RUN_MAX" ]; then
    stop_reason="stopped: over $RUN_MAX s"
  fi
  if [ -n "$stop_reason" ]; then
    log "STOP: $ID: $stop_reason"; echo "$stop_reason" > "$R/STOP.txt"; rr_stop "$J" "$R"; break
  fi
  sleep 60
done
wait $DRV; drc=$?
echo "driver_exit=$drc first_stats_row_s=${first:-none}" > "$R/driver-exit.txt"
for p in a:$NA b:$NB; do
  $S -w "${p#*:}" -J rr_cache bash -c "echo node-${p%%:*} files=\$(find '$RR_FA4_CACHE' -type f 2>/dev/null | wc -l)"
done > "$R/fa4-cache-after.txt" 2>&1
rr_stop "$J" "$R"
python3 "$D/rr_check.py" "$R" --actor-node "$ACTOR_NODE" --tree-id "$TREE_ID" --cpus "$CPN" --expect "$EXPECT" > "$R/check.json"; crc=$?
log "$ID done driver_exit=$drc check_exit=$crc $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["verdict"], "expectation", d.get("expectation"), d.get("problems"))' "$R/check.json")"
exit $crc
