#!/bin/bash
# RFC #428 baseline B on 4 x H100: build, TP4 chain to l2, then per row (priority order)
# the l2-matrix ablation and the GSM8K drift on frozen tokens. See README.md.
#
#   SRC=<clean detached tree> OUT=<node-local dir> CKPT=<checkpoint> CUDA13=<CUDA 13 home> \
#   PY=<training env python> CAP_HOURS=9.5 bash run.sh
#
# A step starts only if its estimated duration still fits before CAP_HOURS (counted from the
# start of this script); later steps are then recorded as SKIP in steps.txt. Rerunning the
# script resumes: finished steps are kept.
set -uo pipefail
: "${SRC:?}" "${OUT:?}" "${CKPT:?}" "${CUDA13:?}" "${PY:?}"
CAP_HOURS=${CAP_HOURS:-9.5}
HERE=$(cd "$(dirname "$0")" && pwd)
ROWS=${ROWS:-A1 A6 A11 A9 A2 A7 A4 A3 A5 A8a A8b A10 A4b}
mkdir -p "$OUT"/{A,B,C/rows,C/gsm8k/workers,C/gsm8k/logs}
STEPS=$OUT/steps.txt
START=$(date +%s)
DEADLINE=$(awk -v s="$START" -v h="$CAP_HOURS" 'BEGIN { printf "%d", s + h * 3600 }')

unset CUDA_DEVICE_MAX_CONNECTIONS PYTHONPATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRITON_F32_DEFAULT=ieee
# vLLM rollout: no AOT compile, no static CUDA launcher (both hit "CUDA driver error: file not
# found" on a shared cache). Every engine here is eager, so these change no kernel.
export VLLM_USE_AOT_COMPILE=0 TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0
export VLLM_CACHE_ROOT=$OUT/vllm-cache
mkdir -p "$VLLM_CACHE_ROOT"

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STEPS"; }
fits() { [ $(($(date +%s) + $1 * 60)) -le "$DEADLINE" ]; }
done_ok() { grep -qxF "END $1 rc=0" <(sed 's/^\[[^]]*\] //' "$STEPS" 2>/dev/null); }
run_step() {  # name, estimated minutes, command...
  local name=$1 minutes=$2; shift 2
  if done_ok "$name"; then return 0; fi
  if ! fits "$minutes"; then log "SKIP $name (cap)"; return 2; fi
  log "START $name"; "$@"; local rc=$?; log "END $name rc=$rc"; return $rc
}

build() {
  cd "$SRC" && "$PY" setup.py build_ext --inplace > "$OUT/A/build.log" 2>&1 || return 1
  "$PY" -c "import rl_engine._C as c; print(c.__file__)" > "$OUT/A/c-file.txt" 2>&1 || return 1
  grep -q "^$SRC/" "$OUT/A/c-file.txt" || return 1
  [ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]
}
chain() {
  cd "$SRC" && "$PY" tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 \
    --runs-root "$OUT/B/runs" --checkpoint "$CKPT" --cuda-home "$CUDA13" --python "$PY" \
    > "$OUT/B/chain.log" 2>&1
}
l2_run() { ls -d "$OUT"/B/runs/*-l2-* 2>/dev/null | tail -1; }
row_l2() {  # the row's l2 matrix and first drift (no 48-layer profile)
  local L2; L2=$(l2_run)
  if [ -e "$OUT/C/rows/$1" ]; then mv "$OUT/C/rows/$1" "$OUT/C/rows/$1.attempt-$(date +%s)"; fi
  "$PY" "$L2/source/tools/validation/models/qwen3_next/qwen3_next_ablation.py" --l2-run "$L2" \
    --row "$1" --out "$OUT/C/rows/$1" --skip-profile > "$OUT/C/rows/$1.log" 2>&1
}
gsm8k() {  # rows "A0,<row>": rollout and replay of the frozen B200 A0 tokens
  local L2 row; L2=$(l2_run)
  "$PY" "$L2/source/benchmarks/models/qwen3_next/qwen3_next_ablation_bench.py" --run "$L2" \
    --out "$OUT/C/gsm8k" --rows "$1" --steps gsm8k-rollout,gsm8k-replay \
    >> "$OUT/C/gsm8k.log" 2>&1 || return 1
  # The bench records a failed worker in report.json and exits 0: check both results exist.
  for row in ${1//,/ }; do
    for step in gsm8k-rollout gsm8k-replay; do
      [ -f "$OUT/C/gsm8k/workers/$row-$step.json" ] || return 1
    done
  done
}

log "BEGIN cap=${CAP_HOURS}h rows=$ROWS"
run_step build 15 build || { log "STOP build failed"; exit 1; }
run_step chain 120 chain || { log "STOP chain failed"; exit 1; }
[ -n "$(l2_run)" ] || { log "STOP no l2 run"; exit 1; }
for f in gsm8k-prompts.json gsm8k-tokens.json; do [ -f "$OUT/C/gsm8k/$f" ] || cp "$HERE/$f" "$OUT/C/gsm8k/"; done
run_step gsm8k-A0 25 gsm8k A0
for row in $ROWS; do
  run_step "l2-$row" 45 row_l2 "$row"
  if done_ok gsm8k-A0; then run_step "gsm8k-$row" 20 gsm8k "A0,$row"; fi
done
# Final report over every row whose GSM8K steps finished (cached results only, minutes).
done_rows=A0
for row in $ROWS; do
  if done_ok "gsm8k-$row"; then done_rows="$done_rows,$row"; fi
done
log "START gsm8k-report rows=$done_rows"; gsm8k "$done_rows"; log "END gsm8k-report rc=$?"
log "ALL_DONE"
