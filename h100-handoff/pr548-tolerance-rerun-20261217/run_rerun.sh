#!/usr/bin/env bash
# PR #548: rerun the 12 FP32 comparisons of step 3 with the proposed compare_fixed
# (review/548-tolerance-proposal @ 0f2cc3e05). CPU only; reads the kept tensors, changes nothing.
#
# The arguments are the ones qualify_candidate.sbatch passes at the PR head, including
# --checkpoint for the TP2-vs-TP4 comparisons (step 6 ran those without it). The 6 BF16
# comparisons are not rerun: the proposed rules apply to FP32 pairs only, so their verdict is the
# step-6 one, which summarize_rerun.py carries over.
#
# Usage:
#   bash run_rerun.sh <src> <trainer-python> <checkpoint> <ref> <step3 results> <out dir>
# <src>: clean checkout at 0f2cc3e05. <ref>: the frozen reference directory step 3 used (it holds
# acceptance.json). <step3 results>: step 3's `candidate-report-only` directory. <out dir>: new.
# Environment (optional): JOBS=4 comparisons at a time, CAP_COMPARE=7200 seconds each,
# RESUME=1 to continue in an existing <out dir>: comparisons whose .json exists are skipped
# (compare_fixed writes its output only when it finishes, so a killed one has none).
set -uo pipefail
src=$1 python_bin=$2 checkpoint=$3 ref=$4 results=$5 out=$6
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
expected=0f2cc3e05afff146c406d2d7ae086c345b194c91
JOBS=${JOBS:-4} CAP_COMPARE=${CAP_COMPARE:-7200}
RESUME=${RESUME:-0}
[[ ! -e $out || $RESUME == 1 ]] || { echo "out dir exists (RESUME=1 to continue)" >&2; exit 2; }
cd "$src" || exit 2
[[ $(git rev-parse HEAD) == "$expected" ]] || { echo "<src> is not at $expected" >&2; exit 2; }
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "source tree is not clean" >&2; exit 2; }
mkdir -p "$out"
if [[ -f $out/commit.txt && $(cat "$out/commit.txt") != "$expected" ]]; then
  echo "out dir was started at another commit" >&2; exit 2
fi
git rev-parse HEAD > "$out/commit.txt"
sha256sum "$ref/acceptance.json" | cut -d' ' -f1 > "$out/acceptance-sha256.txt"
export PYTHONPATH="$src" PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source tools/validation/models/qwen3_ppo/fixed_matrix.sh
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$out/steps.txt"; }

# One line per comparison: <name> <left run> <right run> <bounds> <--tp-comparison or ->
jobs_file="$out/jobs.txt"
: > "$jobs_file"
for engine in megatron deepspeed; do
  for role in actor critic; do
    sizes=$(fixed_tp_sizes "$engine" fp32 "$role")
    for tp in $sizes; do
      echo "$engine-fp32-$role-tp$tp $ref/$role-fp32-0 $results/$engine-fp32-$role-tp$tp" \
        "$ref/$role-fp32-repeat-bounds.json -" >> "$jobs_file"
    done
    if [[ $sizes == "2 4" ]]; then
      echo "$engine-fp32-$role-tp-comparison $results/$engine-fp32-$role-tp2" \
        "$results/$engine-fp32-$role-tp4 $ref/$role-fp32-repeat-bounds.json --tp-comparison" \
        >> "$jobs_file"
    fi
  done
done
log "begin: $(wc -l < "$jobs_file") comparisons, $JOBS at a time, cap ${CAP_COMPARE}s each, resume $RESUME"

compare() {  # <name> <left> <right> <bounds> <flag>
  local name=$1 flag=()
  [[ $5 == - ]] || flag=("$5")
  if [[ -f $out/$name.json ]]; then log "skip $name (output exists)"; return 0; fi
  rm -f "$out/$name.rc" "$out/$name.seconds"
  log "begin $name"
  local t0=$(date +%s)
  timeout --signal=TERM --kill-after=120 "$CAP_COMPARE" "$python_bin" \
    -m tools.validation.models.qwen3_ppo.compare_fixed "${flag[@]}" --reference "$2" --other "$3" \
    --thresholds "$4" --acceptance-manifest "$ref/acceptance.json" --reference-root "$ref" \
    --checkpoint "$checkpoint" --output "$out/$name.json" > "$out/$name.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/$name.rc"
  echo "$(( $(date +%s) - t0 ))" > "$out/$name.seconds"
  log "end $name rc=$rc wall=$(cat "$out/$name.seconds")s"
}
export -f compare log
export out ref checkpoint python_bin CAP_COMPARE
xargs -P "$JOBS" -L 1 bash -c 'compare "$@"' _ < "$jobs_file"

"$python_bin" "$here/summarize_rerun.py" "$out" "$results" > "$out/summarize.log" 2>&1
log "summary rc=$? (SUMMARY.md, summary.json)"
log "done"
touch "$out/DONE"
