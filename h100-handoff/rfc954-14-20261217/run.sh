#!/usr/bin/env bash
# RFC #954 row 14 (strict D256 attention core): pin check, build, environment check, tests, measurements.
# usage: bash run.sh <RLK> <OUT>
#   RLK  checkout of RL-Kernel at the pinned commit (see README.md)
#   OUT  empty results directory; measure.py must sit next to this script
# Uses the first visible GPU. Set CUDA_VISIBLE_DEVICES before calling it.
set -u
HERE=$(dirname "$(readlink -f "$0")")
RLK=$(readlink -f "$1")
OUT=$(readlink -f "$2")
mkdir -p "$OUT/S0" "$OUT/S1" "$OUT/S2" "$OUT/S3"
cd "$RLK" || exit 2

PIN=f2e549681d6fd8f2917d970caf43dad4bb5cb319
if [ "$(git rev-parse HEAD)" != "$PIN" ]; then
  echo "pin mismatch: HEAD is $(git rev-parse HEAD), expected $PIN"; exit 3
fi

# Node-local, run-unique compile caches (a cache on the shared file system races).
C=/tmp/rfc954-$(date +%s)-$$
mkdir -p "$C/triton" "$C/inductor"
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor

echo "== S0: build and environment"
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$OUT/S0/gpus-before.txt"
git rev-parse HEAD > "$OUT/S0/head.txt"
git status --porcelain > "$OUT/S0/tree-before.txt"
KERNEL_ALIGN_FORCE_SM90=${FORCE_SM90:-1} MAX_JOBS=32 python setup.py build_ext --inplace > "$OUT/S0/build.log" 2>&1
echo "build rc=$?"
PYTHONPATH="$RLK" python - > "$OUT/S0/env.txt" 2>&1 <<'PY'
import torch, triton
from rl_engine.backends.extension import _C
print("torch", torch.__version__, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
print("_C", _C.__file__)
for name in ("deterministic_attention_d256_forward", "deterministic_attention_d256_backward"):
    print(name, hasattr(_C, name))
PY
cat "$OUT/S0/env.txt"

run_pytest() {  # <step dir> <files...>
  local step=$1; shift
  echo "== $step"
  PYTHONPATH="$RLK" python -m pytest -p no:cacheprovider -rfEs -q \
    --junitxml="$OUT/$step/junit.xml" "$@" > "$OUT/$step/tests.txt" 2>&1
  echo "$step rc=$?"
  tail -3 "$OUT/$step/tests.txt"
}
# S1: the row 14 file (58 tests: CUDA and Triton).
run_pytest S1 tests/ops/attention/test_attention_core_d256.py
# S2: accuracy, CUDA/Triton agreement, full Q24/KV4 bit checks and latency at 8192 / 32768 tokens.
echo "== S2"
PYTHONPATH="$RLK" python "$HERE/measure.py" > "$OUT/S2/measure.txt" 2>&1
echo "S2 rc=$?"
cat "$OUT/S2/measure.txt"
# S3: regression over the attention tests, dispatch and contract.
run_pytest S3 tests/ops/attention tests/runtime/test_attention_dispatch.py \
  tests/contracts/operators/test_attention_contract.py

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
