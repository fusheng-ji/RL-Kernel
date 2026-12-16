#!/usr/bin/env bash
# PR #548 step 6 in REPORT-ONLY mode (2026-12-15).
#
# Runs the same commands as tools/validation/models/qwen3_ppo/qualify_candidate.sbatch at the code
# commit in <src>, in the same order, with four differences:
#   1. no stop at the first failing comparison: every step runs, and its exit code is recorded;
#   2. every step has a wall-time cap (`timeout`), and the whole run has one;
#   3. steps that already have a `.rc` file are skipped, so after an infrastructure failure the
#      script can be started again on the same result directory (README, "Bounded rerun");
#   4. the tiny-GPT regression drops `--actor-tp 2`: check_tp_ppo_rollout at c54fe2fb has no such
#      flag (its actor TP is fixed at 2), so the sbatch line exits 2 before any GPU work.
# Pass/fail is not decided here: summarize_report_only.py reads the outputs and judges every run
# against the frozen bounds only.
#
# Usage:
#   bash run_step6_report_only.sh <src> <trainer-python> <vllm-python> <overlay> <checkpoint> \
#        <reference run dir> <result dir>
# Environment (optional):
#   PRUNE_PASSING=1   delete the .pt tensors of a row's runs once every comparison of that row
#                     (against the reference, and TP2 vs TP4) is written and within its frozen
#                     bounds (default 1). A row with any tensor over its bound keeps its tensors.
#   MIN_FREE_GB=150   free space needed under <result dir> before each training run (default 150).
set -uo pipefail

src=$1 python_bin=$2 vllm_python=$3 overlay=$4 checkpoint=$5 reference_root=$6 result_dir=$7
handoff_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
acceptance_manifest="$reference_root/acceptance.json"
PRUNE_PASSING=${PRUNE_PASSING:-1}
MIN_FREE_GB=${MIN_FREE_GB:-150}

# Wall-time caps in seconds. Round 2 on 4 x H100: verify_reference 52 min, training runs
# 1209-1322 s, comparisons about 30 min each.
CAP_RUN=${CAP_RUN:-3600}          # one training run (check_qwen3_fixed)
CAP_COMPARE=${CAP_COMPARE:-7200}  # one compare_fixed
CAP_TINY=${CAP_TINY:-2700}        # one tiny-GPT regression
CAP_TOTAL=${CAP_TOTAL:-72000}     # the whole script, 20 h
start_epoch=$(date +%s)

cd "$src" || exit 2
if [[ -n $(git status --porcelain) ]]; then echo "source tree is not clean" >&2; exit 2; fi
source tools/validation/models/qwen3_ppo/fixed_matrix.sh
mkdir -p "$result_dir"
export PYTHONPATH="$src:$overlay"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$result_dir/steps.txt"; }

if [[ ! -f "$result_dir/commit.txt" ]]; then
  git rev-parse HEAD > "$result_dir/commit.txt"
  nvidia-smi -q > "$result_dir/device.txt"
  "$python_bin" -m pip freeze > "$result_dir/dependencies.txt"
  "$python_bin" -m pip list --path "$overlay" --format=json > "$result_dir/framework-dependencies.json"
  sha256sum "$acceptance_manifest" | cut -d' ' -f1 > "$result_dir/acceptance-sha256.txt"
elif [[ $(git rev-parse HEAD) != $(cat "$result_dir/commit.txt") ]]; then
  echo "result dir was started at another commit" >&2; exit 2
fi

# run_step <name> <cap seconds> <command...>: skip if <name>.rc exists, else run with the cap and
# write the exit code (124 = cap reached) and the wall time.
run_step() {
  local name=$1 cap=$2; shift 2
  if [[ -f "$result_dir/$name.rc" ]]; then log "skip $name (rc $(cat "$result_dir/$name.rc"))"; return 0; fi
  local elapsed=$(( $(date +%s) - start_epoch ))
  if (( elapsed + 60 > CAP_TOTAL )); then
    log "STOP total cap reached before $name"; echo "total-cap" > "$result_dir/STOPPED"; exit 3
  fi
  local left=$(( CAP_TOTAL - elapsed )); (( cap > left )) && cap=$left
  log "begin $name (cap ${cap}s)"
  local t0=$(date +%s)
  timeout --signal=TERM --kill-after=120 "$cap" "$@"
  local rc=$?
  echo "$rc" > "$result_dir/$name.rc"
  echo "$(( $(date +%s) - t0 ))" > "$result_dir/$name.seconds"
  log "end $name rc=$rc wall=$(cat "$result_dir/$name.seconds")s"
}

check_disk() {
  local free_gb=$(( $(df --output=avail -B1G "$result_dir" | tail -1) ))
  if (( free_gb < MIN_FREE_GB )); then
    log "STOP only ${free_gb} GB free under the result dir (need ${MIN_FREE_GB})"
    echo "disk" > "$result_dir/STOPPED"; exit 4
  fi
}

within_bounds() {  # <comparison.json> <bounds.json>: exit 0 iff every tensor is within its frozen bound
  "$python_bin" "$handoff_dir/summarize_report_only.py" --within-bounds "$1" "$2"
}

prune() {  # <run dir>: delete tensors, keep every .json
  [[ $PRUNE_PASSING == 1 ]] || return 0
  find "$1" -maxdepth 1 -name '*.pt' -delete
  log "pruned tensors of $(basename "$1")"
}

for engine in megatron deepspeed; do
  for precision in fp32 bf16; do
    for role in actor critic; do
      sizes=$(fixed_tp_sizes "$engine" "$precision" "$role")
      bounds="$reference_root/$role-fp32-repeat-bounds.json"
      [[ $precision == bf16 ]] && bounds="$reference_root/$role-cross-precision-bounds.json"
      for tp in $sizes; do
        name="$engine-$precision-$role-tp$tp"
        run="$result_dir/$name"
        [[ -f "$result_dir/$name.rc" ]] || check_disk
        run_step "$name" "$CAP_RUN" \
          bash -c '"$0" -m torch.distributed.run --standalone --nproc_per_node="$1" \
            -m tests.distributed.tp.check_qwen3_fixed --framework "$2" --precision "$3" \
            --role "$4" --checkpoint "$5" --rollout "$6/rollout" --targets "$6/targets" \
            --acceptance-manifest "$7" --output "$8" > "$8.log" 2>&1' \
          "$python_bin" "$tp" "$engine" "$precision" "$role" "$checkpoint" "$reference_root" \
          "$acceptance_manifest" "$run"
        if [[ $(cat "$result_dir/$name.rc") != 0 ]]; then
          log "no comparison for $name: training run rc $(cat "$result_dir/$name.rc")"
          continue
        fi
        run_step "$name.compare" "$CAP_COMPARE" \
          bash -c '"$0" -m tools.validation.models.qwen3_ppo.compare_fixed --reference "$1" \
            --other "$2" --thresholds "$3" --acceptance-manifest "$4" --reference-root "$5" \
            --checkpoint "$6" --output "$2/comparison.json" > "$2.compare.log" 2>&1' \
          "$python_bin" "$reference_root/$role-fp32-0" "$run" "$bounds" "$acceptance_manifest" \
          "$reference_root" "$checkpoint"
      done
      if [[ $sizes == "2 4" ]]; then
        left="$result_dir/$engine-$precision-$role-tp2" right="$result_dir/$engine-$precision-$role-tp4"
        name="$engine-$precision-$role-tp-comparison"
        if [[ $(cat "$left.rc" 2>/dev/null) == 0 && $(cat "$right.rc" 2>/dev/null) == 0 ]]; then
          run_step "$name" "$CAP_COMPARE" \
            bash -c '"$0" -m tools.validation.models.qwen3_ppo.compare_fixed --tp-comparison \
              --reference "$1" --other "$2" --thresholds "$3" --acceptance-manifest "$4" \
              --reference-root "$5" --output "$6.json" > "$6.log" 2>&1' \
            "$python_bin" "$left" "$right" "$reference_root/$role-$precision-repeat-bounds.json" \
            "$acceptance_manifest" "$reference_root" "$result_dir/$name"
        else
          log "no $name: a training run of this row did not complete"
        fi
      fi
      # Prune a row only when every comparison of the row exists and is within its frozen bounds.
      row_ok=1
      for tp in $sizes; do
        run="$result_dir/$engine-$precision-$role-tp$tp"
        [[ -f "$run/comparison.json" ]] && within_bounds "$run/comparison.json" "$bounds" || row_ok=0
      done
      if [[ $sizes == "2 4" ]]; then
        tpc="$result_dir/$engine-$precision-$role-tp-comparison.json"
        [[ -f "$tpc" ]] && within_bounds "$tpc" "$reference_root/$role-$precision-repeat-bounds.json" || row_ok=0
      fi
      if (( row_ok )); then
        for tp in $sizes; do prune "$result_dir/$engine-$precision-$role-tp$tp"; done
      fi
    done
  done
  # The pretrained two-round vLLM topologies are not run (they need more than four 94 GB GPUs).
  run_step "$engine-tiny" "$CAP_TINY" \
    bash -c '"$0" -m torch.distributed.run --standalone --nproc_per_node=4 \
      -m tests.distributed.tp.check_tp_ppo_rollout --framework "$1" --critic-tp 1 \
      --vllm-python "$2" --gpu-layout dedicated --output "$3" > "$3.log" 2>&1' \
    "$python_bin" "$engine" "$vllm_python" "$result_dir/$engine-tiny"
done

"$python_bin" "$handoff_dir/summarize_report_only.py" "$result_dir" "$reference_root" \
  > "$result_dir/summarize.log" 2>&1
log "summary rc=$? (summary.md, summary.tsv, summary.json)"
git status --porcelain > "$result_dir/status-after.txt"
log "done"
touch "$result_dir/DONE"
