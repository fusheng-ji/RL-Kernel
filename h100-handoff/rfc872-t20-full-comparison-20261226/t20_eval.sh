#!/usr/bin/env bash
# Held-out evaluation of one attempt's checkpoints on all 8 GPUs (8 shards, native vLLM TP1, no
# RL-Kernel plug-in or variables), after its Ray cluster is stopped. Finished files are skipped, so a
# repeat resumes. The base model (updates 0) is the same for every run: files another run has are
# copied, and only missing ones are computed. When all files are there, the checkpoints are deleted,
# except every 50th update and the last (T20_KEEP_CHECKPOINTS=1 keeps all).
# usage: bash t20_eval.sh JOB ROOT RUN_ID       (exit 1 = did not start)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t20_env.sh"
J=${1:?job}; ROOT=${2:?root}; ID=${3:?run id}
R=$ROOT/runs/$ID; [ -d "$R/launch" ] || { log "STOP: no run $ID"; exit 1; }
for f in "$ROOT"/runs/*/eval/*/step_00000.json; do
  [ -f "$f" ] || continue
  b=$(basename "$(dirname "$f")"); mkdir -p "$R/eval/$b"
  [ -f "$R/eval/$b/step_00000.json" ] || cp "$f" "$R/eval/$b/step_00000.json"
done
extra=(--protocol "$T20_PROTOCOL" --base-model "$T17_MODEL")
t19s_clean_launch_shell
mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
[ -n "$CPN" ] || { log "STOP: evaluation $ID: 2 nodes expected"; exit 1; }
busy=$(t20_steps "$J" | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: evaluation $ID: $busy t20 steps still running"; exit 1; }
mkdir -p "$R/eval-logs"
args=$(printf "'%s' " "${extra[@]}")
log "evaluation $ID start"
t0=$SECONDS
for k in 0 1; do
  setsid nohup srun --jobid="$J" --overlap --ntasks=1 -c "$CPN" -w "${N[$k]}" -J t20_eval bash -c "
    source '$D/t20_env.sh'; t19s_bundle_env
    for v in \$(env | cut -d= -f1 | grep -E '^(RL_KERNEL_|VIME_RL_KERNEL_)' || true); do unset \$v; done
    export VLLM_PLUGINS='' HF_HUB_OFFLINE=1
    for g in 0 1 2 3; do
      s=\$(( $k * 4 + g ))
      mkdir -p /tmp/t20e-$J-\$g
      CUDA_VISIBLE_DEVICES=\$g TMPDIR=/tmp/t20e-$J-\$g python -m '$T20_PKG.eval_heldout' \
        --run-dir '$R' --data '$T17_DATA' --shard \$s/8 $args > '$R/eval-logs/shard-'\$s'.log' 2>&1 &
    done
    wait" < /dev/null > "$R/eval-logs/step-$k.log" 2>&1 &
done
wait
log "evaluation $ID ended after $(( (SECONDS - t0) / 60 )) min: $(find "$R/eval" -name 'step_*.json' 2>/dev/null | wc -l) result files"
(t19s_bundle_env; python -m "$T20_PKG.capture" "$R") >> "$R/eval-logs/capture.log" 2>&1
if [ "${T20_KEEP_CHECKPOINTS:-0}" != 1 ]; then  # not --delete-after-eval, see t20_clean.py
  (t19s_bundle_env; python "$D/t20_clean.py" "$R" "$T20_PROTOCOL") > "$R/eval-logs/clean.log" 2>&1 || log "evaluation $ID: checkpoints not cleaned (eval-logs/clean.log)"
fi
grep -l 'Traceback' "$R"/eval-logs/shard-*.log 2>/dev/null | sed 's/^/evaluation log with errors: /'
exit 0
