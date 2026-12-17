#!/usr/bin/env bash
# PR #548 step 6, open item B: diagnose_rule_tolerance.py on every FP32 comparison of the step-3
# result directory. CPU only; reads the kept tensors and changes nothing in them.
#
# Usage:
#   bash run_diag.sh <src> <trainer-python> <checkpoint> <ref> <step3 results> <out dir>
# <ref> is the frozen reference run directory (the one step 3 used), <step3 results> the
# `candidate-report-only` directory of step 3, <out dir> a new directory.
set -uo pipefail
src=$1 python_bin=$2 checkpoint=$3 ref=$4 results=$5 out=$6
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ ! -e $out ]] || { echo "out dir exists" >&2; exit 2; }
mkdir -p "$out"
cd "$src" || exit 2
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "source tree is not clean" >&2; exit 2; }
git rev-parse HEAD > "$out/commit.txt"
export PYTHONPATH="$src" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$out/steps.txt"; }

diag() {  # <name> <left run> <right run> <comparison json>
  local name=$1
  if [[ ! -f $4 ]]; then log "skip $name (no comparison file)"; return; fi
  log "begin $name"
  timeout 1800 "$python_bin" "$here/diagnose_rule_tolerance.py" --reference "$2" --other "$3" \
    --comparison "$4" --checkpoint "$checkpoint" --output "$out/$name.json" > "$out/$name.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/$name.rc"
  log "end $name rc=$rc"
}

for engine in megatron deepspeed; do
  # candidates against the HF FP32 reference (the comparisons the PR-head rule ran on)
  for run in fp32-actor-tp4 fp32-critic-tp2 fp32-critic-tp4; do
    role=${run#fp32-}; role=${role%-tp*}
    diag "$engine-$run" "$ref/$role-fp32-0" "$results/$engine-$run" "$results/$engine-$run/comparison.json"
  done
  # TP2 vs TP4 (step 6 ran these without the rule)
  for role in actor critic; do
    diag "$engine-fp32-$role-tp-comparison" "$results/$engine-fp32-$role-tp2" \
      "$results/$engine-fp32-$role-tp4" "$results/$engine-fp32-$role-tp-comparison.json"
  done
done
log "done"
touch "$out/DONE"
