#!/bin/bash
# RFC #428 baseline C on one 4 x H100 node: build, TP4 chain to l2, then per arm 8 forward-only
# steps in two phases on the same four GPUs (record the rollouts with the engine, then score
# them with the trainer). See README.md.
#
#   SRC=<clean detached tree> OUT=<node-local dir> CKPT=<checkpoint> CUDA13=<CUDA 13 home> \
#   PY=<training env python> CAP_HOURS=9.5 bash run.sh
#
# A step starts only if its estimated duration still fits before CAP_HOURS (counted from the
# start of this script); later steps are recorded as SKIP in steps.txt. Rerunning the script
# resumes: finished steps are kept.
set -uo pipefail
: "${SRC:?}" "${OUT:?}" "${CKPT:?}" "${CUDA13:?}" "${PY:?}"
CAP_HOURS=${CAP_HOURS:-9.5}
STEPS_PER_ARM=${STEPS_PER_ARM:-8}
HERE=$(cd "$(dirname "$0")" && pwd)
ARMS=${ARMS:-s0 s3_r3 s4_fp16 strict}
mkdir -p "$OUT"/{A,B,C}
nvidia-smi --query-gpu=name,driver_version --format=csv > "$OUT/A/gpus.txt" 2>&1
"$PY" -m pip list 2>/dev/null | grep -iE '^(torch|vllm|flashinfer-python|transformer.engine|megatron-core|vime|numpy) ' > "$OUT/A/pip.txt"
STEPS=$OUT/steps.txt
START=$(date +%s)
DEADLINE=$(awk -v s="$START" -v h="$CAP_HOURS" 'BEGIN { printf "%d", s + h * 3600 }')

unset CUDA_DEVICE_MAX_CONNECTIONS PYTHONPATH MITIGATION_MEMORY_CAP_GIB
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRITON_F32_DEFAULT=ieee
# The harness sets what each engine and trainer needs (no AOT compile, no static CUDA launcher
# for the stock engine and every trainer); nothing else is exported here.

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STEPS"; }
fits() { [ $(($(date +%s) + $1 * 60)) -le "$DEADLINE" ]; }
done_ok() { grep -qxF "END $1 rc=0" <(sed 's/^\[[^]]*\] //' "$STEPS" 2>/dev/null); }
run_step() {  # name, estimated minutes, command...
  local name=$1 minutes=$2; shift 2
  if done_ok "$name"; then return 0; fi
  if ! fits "$minutes"; then log "SKIP $name (cap)"; return 2; fi
  # every step starts with an empty vLLM compile cache of its own
  export VLLM_CACHE_ROOT="$OUT/vllm-cache/$name"; mkdir -p "$VLLM_CACHE_ROOT"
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
forward_only() {  # arm: the stock engine in this process keeps RL-Kernel's vLLM plugin out
  local L2 extra=""; L2=$(l2_run)
  [ "$1" = strict ] && extra="--require-zero-gap"
  if [ -e "$OUT/C/fo-$1" ]; then mv "$OUT/C/fo-$1" "$OUT/C/fo-$1.attempt-$(date +%s)"; fi
  CUDA_VISIBLE_DEVICES=0,1,2,3 "$PY" "$L2/source/benchmarks/models/qwen3_next/qwen3_next_mitigation.py" run \
    --run "$L2" --out "$OUT/C/fo-$1" --qa "$HERE/gsm8k-test-qa.jsonl" --pool "$HERE/pool.json" \
    --arm "$1" --steps "$STEPS_PER_ARM" --seed 0 --forward-only $extra > "$OUT/C/fo-$1.log" 2>&1 || return 1
  [ "$(ls "$OUT/C/fo-$1/steps" 2>/dev/null | wc -l)" -eq "$STEPS_PER_ARM" ]
}

log "BEGIN cap=${CAP_HOURS}h arms=$ARMS steps=$STEPS_PER_ARM"
run_step build 15 build || { log "STOP build failed"; exit 1; }
run_step chain 120 chain || { log "STOP chain failed"; exit 1; }
[ -n "$(l2_run)" ] || { log "STOP no l2 run"; exit 1; }
for arm in $ARMS; do
  case $arm in strict) minutes=120 ;; *) minutes=40 ;; esac
  run_step "fo-$arm" "$minutes" forward_only "$arm"
done
log "ALL_DONE"
