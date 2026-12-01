#!/usr/bin/env bash
# Held-out evaluation of one training run's HF checkpoints on all 8 GPUs (8 shards, native vLLM TP1),
# after the run's Ray cluster is stopped. Finished files are skipped, so a rerun resumes.
# Checkpoints are deleted once all their sets are written, except the last one (T17_KEEP_CHECKPOINTS=1 keeps all).
# usage (login shell): bash t17_eval.sh JOB RUN_ID [--base] [--protocol FILE]
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t17_env.sh"
J=${1:?job}; ID=${2:?run id}; shift 2
R=$T17_OUT/runs/$ID; [ -d "$R/launch" ] || { log "STOP: no run $ID"; exit 1; }
extra=(); proto=()
while [ $# -gt 0 ]; do
  case $1 in
    --base) extra+=(--base-model "$T17_MODEL") ;;
    --protocol) proto=(--protocol "$2"); shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac; shift
done
[ "${T17_KEEP_CHECKPOINTS:-0}" = 1 ] || extra+=(--delete-after-eval)
t17_clean_launch_shell
mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
busy=$(t17_steps "$J" | grep -c . || true)
[ "$busy" = 0 ] || { log "STOP: eval $ID: $busy t17 steps still running"; exit 1; }
mkdir -p "$R/eval-logs"
args=$(printf "'%s' " "${proto[@]}" "${extra[@]}")
log "eval $ID start ${proto[*]} ${extra[*]}"
t0=$SECONDS
for k in 0 1; do
  srun --jobid="$J" --overlap --ntasks=1 -c "$CPN" -w "${N[$k]}" -J t17_eval bash -c "
    source '$D/t17_env.sh'; t17_bundle_env
    for v in \$(env | cut -d= -f1 | grep -E '^(RL_KERNEL_|VIME_RL_KERNEL_)' || true); do unset \$v; done
    export VLLM_PLUGINS='' HF_HUB_OFFLINE=1
    for g in 0 1 2 3; do
      s=\$(( $k * 4 + g ))
      mkdir -p /tmp/t17e-$J-\$g
      CUDA_VISIBLE_DEVICES=\$g TMPDIR=/tmp/t17e-$J-\$g python -m '$T17_PKG.eval_heldout' \
        --run-dir '$R' --data '$T17_DATA' --shard \$s/8 $args > '$R/eval-logs/shard-'\$s'.log' 2>&1 &
    done
    wait" &
done
wait
log "eval $ID done in $(( (SECONDS - t0) / 60 )) min: $(find "$R/eval" -name 'step_*.json' 2>/dev/null | wc -l) result files"
(t17_bundle_env; python -m "$T17_PKG.capture" "$R") >> "$R/eval-logs/capture.log" 2>&1
grep -l -iE 'Traceback|Error' "$R"/eval-logs/shard-*.log 2>/dev/null | sed 's/^/eval log with errors: /'
exit 0
