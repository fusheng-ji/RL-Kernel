#!/bin/bash
# INK-43..53 ablation probes + INK-23 / INK-34 / INK-71 sequence checks on one H100.
# Usage (from any directory):
#   W=<W> PY=<PY> WORK=<WORK> TAG=<TAG> bash <THIS_DIR>/scripts/run_stage.sh A0 A1 A2 A3 A4 A5 A6 A7
# W    : detached worktree at the code commit below (clean)
# PY   : python of an existing environment (torch 2.13.0+cu130, Triton 3.7.1 on B200)
# WORK : scratch directory holding models/Inkling-2-Mini-bf16; outputs go to
#        $WORK/ink56-abl-$TAG/<stage>/
# TAG  : new value for every rerun
# Exactly one GPU must be visible (CUDA_VISIBLE_DEVICES=<one H100>).
set -uo pipefail
EXPECTED_HEAD=7e370d7145a0594053131d3a6b4f0f0d9fc94bbd
EXPECTED_TREE=4c0f2f3f83a90ddb4e603cd814cbde8e989550f7
THIS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${W:?set W}" "${PY:?set PY}" "${WORK:?set WORK}" "${TAG:?set TAG}"
ROOT=$WORK/ink56-abl-$TAG
CKPT=$WORK/models/Inkling-2-Mini-bf16
SAMPLES=$THIS/reference/samples-tokens.json
mkdir -p "$ROOT" "$WORK/tmp-ink56-abl-$TAG"
export PYTHONPATH=$W OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TRITON_CACHE_DIR=$WORK/triton-cache-ink56-abl-$TAG TMPDIR=$WORK/tmp-ink56-abl-$TAG
cd "$W" || exit 2

head=$(git rev-parse HEAD) tree=$(git rev-parse 'HEAD^{tree}')
if [ "$head" != "$EXPECTED_HEAD" ] || [ "$tree" != "$EXPECTED_TREE" ]; then
  echo "wrong code commit: HEAD $head tree $tree (expected $EXPECTED_HEAD / $EXPECTED_TREE)"; exit 2
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "worktree is not clean"; git status --porcelain --untracked-files=no; exit 2
fi

check() {  # check.py <stage> <stage dir>: prints the gate lines and PASS/FAIL last
  "$PY" "$THIS/scripts/check.py" "$1" "$D" "$THIS/reference" > "$D/check.txt" 2>&1
  tail -1 "$D/check.txt"
}

stage_A0() {  # environment, SM90, checkpoint identity, imports
  "$PY" - > "$D/env.txt" 2>&1 <<'EOF'
import sys, torch, triton
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__)
print("visible_gpus", torch.cuda.device_count())
print("device", torch.cuda.get_device_name(0))
print("capability", ".".join(map(str, torch.cuda.get_device_capability(0))))
import rl_engine.models.inkling2.strict as s
import rl_engine.validation.ablation.inkling2.model_probes as p
print("imports_ok", s.__name__, p.__name__)
EOF
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv > "$D/gpu.txt" 2>&1
  echo "code_head $head" >> "$D/env.txt"; echo "code_tree $tree" >> "$D/env.txt"
  (cd "$CKPT" && find . -type f -not -path './.cache/*' -print0 | sort -z | xargs -0 sha256sum) \
    | LC_ALL=C sort -k2 > "$D/checkpoint-bf16.sha256"
  if diff "$D/checkpoint-bf16.sha256" <(LC_ALL=C sort -k2 "$THIS/reference/checkpoint-bf16.sha256") \
      > "$D/checkpoint.diff"; then echo "checkpoint_identical True" >> "$D/env.txt"
  else echo "checkpoint_identical False" >> "$D/env.txt"; fi
  if grep -q '^capability 9.0$' "$D/env.txt" && grep -q '^visible_gpus 1$' "$D/env.txt" \
     && grep -q '^imports_ok' "$D/env.txt" && grep -q '^checkpoint_identical True' "$D/env.txt"
  then echo PASS; else echo FAIL; fi
}

stage_A1() {  # tiny random-weight tests (driver, INK-23 schedule, sequence contracts)
  "$PY" -m pytest -q -p no:cacheprovider -rfEs tests/models/inkling2/test_ablation_model_probes.py \
    tests/models/inkling2/test_sequence_contracts.py > "$D/pytest.txt" 2>&1
  echo "rc=$?" >> "$D/pytest.txt"
  check A1
}

stage_A2() {  # every ablation probe on the real weights
  timeout 14400 "$PY" scripts/inkling2_ablation_model_probes.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --skip-recompute --out "$D/probes" > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A2
}

stage_A3() {  # INK-23 recompute order + bitwise backward on the real weights
  timeout 7200 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check recompute --out "$D" > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A3
}

stage_A4() {  # INK-34 chunked prefill, cached decode, packing, unrelated-row invariance
  timeout 14400 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check ink34 --out "$D" > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A4
}

stage_A5() {  # INK-71 at 4096 tokens
  timeout 14400 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check long --length 4096 --chunk 1024 --decode 8 --out "$D" \
    > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A5
}

stage_A6() {  # INK-71 at 32768 tokens
  timeout 86400 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check long --length 32768 --chunk 4096 --decode 4 --log-scaling-probe --out "$D" \
    > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A6
}

stage_A7() {  # H100 vs B200 (information only, CPU)
  check A7
}

for s in "$@"; do
  case $s in A0|A1|A2|A3|A4|A5|A6|A7) ;; *) echo "unknown stage $s"; exit 2 ;; esac
  D=$ROOT/$s
  if [ -e "$D" ]; then echo "$D exists: use a new TAG"; exit 2; fi
  mkdir -p "$D"
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$D/gpu_before.txt" 2>&1
  t0=$(date +%s)
  v=$("stage_$s")
  echo "$s $v $(( $(date +%s) - t0 ))s" | tee -a "$ROOT/verdicts.txt"
done

if [ -n "$(git -C "$W" status --porcelain --untracked-files=no)" ]; then
  echo "worktree changed during the run" | tee -a "$ROOT/verdicts.txt"
fi
