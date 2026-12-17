#!/usr/bin/env bash
# RFC #954 rows 07 and 04: real-weight fixtures and the reference operator trace on one H100.
# usage: bash run.sh <RLK> <CKPT> <OUT>
#   RLK   checkout of RL-Kernel at the pinned commit (see README.md)
#   CKPT  directory with the pinned checkpoint files listed in README.md
#   OUT   empty results directory
# Uses the first visible GPU. Set CUDA_VISIBLE_DEVICES before calling it. Builds nothing.
set -u
RLK=$(readlink -f "$1")
CKPT=$(readlink -f "$2")
OUT=$(readlink -f "$3")
mkdir -p "$OUT/S0" "$OUT/S1" "$OUT/S2"
cd "$RLK" || exit 2
export PYTHONPATH="$RLK" PYTHONDONTWRITEBYTECODE=1
W=$(mktemp -d /tmp/rfc954-XXXXXX)   # node-local; holds the materialized fixtures

echo "== S0: environment"
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$OUT/S0/gpus-before.txt"
git rev-parse HEAD > "$OUT/S0/head.txt"
git status --porcelain > "$OUT/S0/tree-before.txt"
python - > "$OUT/S0/env.txt" 2>&1 <<'PY'
import torch, transformers, safetensors
import transformers.models.qwen3_5
print("torch", torch.__version__, "transformers", transformers.__version__,
      "safetensors", safetensors.__version__)
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
PY
echo "env rc=$?"
cat "$OUT/S0/env.txt"

echo "== S1: tests with the real checkpoint"
RLK_QWEN38_CHECKPOINT_DIR="$CKPT" RLK_QWEN38_REQUIRE_REAL=1 \
  python -m pytest tests/models/qwen3_5 -p no:cacheprovider -rfEs -q \
  --junitxml="$OUT/S1/junit.xml" > "$OUT/S1/tests.txt" 2>&1
echo "S1 rc=$?"
tail -3 "$OUT/S1/tests.txt"

echo "== S2: rebuild both fixtures, trace them on the reference code, check strict"
for f in l4 l8; do
  python -m rl_engine.validation.fixtures.qwen3_8_slices materialize \
    --checkpoint-dir "$CKPT" --fixture $f --out-dir "$W/$f" > "$OUT/S2/materialize_$f.json" 2>&1
  echo "materialize_$f rc=$?"
  python -m rl_engine.models.qwen3_8.reference_trace \
    --fixture-dir "$W/$f" --out-dir "$OUT/S2/$f" --tokens 64 > "$OUT/S2/trace_$f.txt" 2>&1
  echo "trace_$f rc=$?"
  tail -2 "$OUT/S2/trace_$f.txt"
  python -m rl_engine.models.qwen3_8.operator_sites --num-layers ${f#l} \
    "$OUT/S2/$f/train.json" "$OUT/S2/$f/rollout.json" --mode strict > "$OUT/S2/strict_$f.txt" 2>&1
  echo "strict_$f rc=$? (1 is expected)"
  grep -m1 "OperatorTraceError" "$OUT/S2/strict_$f.txt"
  rm -rf "$W/$f"
done
rmdir "$W"

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
