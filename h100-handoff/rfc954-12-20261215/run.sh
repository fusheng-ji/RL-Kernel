#!/usr/bin/env bash
# RFC #954 row 12 (per-head Q/K RMSNorm, D256): pin check, build, environment check, two pytest runs.
# usage: bash run.sh <RLK> <OUT>
#   RLK  checkout of RL-Kernel at the pinned commit (see README.md)
#   OUT  empty results directory
# Uses the first visible GPU. Set CUDA_VISIBLE_DEVICES before calling it.
set -u
RLK=$(readlink -f "$1")
OUT=$(readlink -f "$2")
mkdir -p "$OUT/S0" "$OUT/S1" "$OUT/S2"
cd "$RLK" || exit 2

PIN=ee95357439ef65a6867ff69b1a203e8f93f7affb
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
KERNEL_ALIGN_FORCE_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > "$OUT/S0/build.log" 2>&1
echo "build rc=$?"
PYTHONPATH="$RLK" python - > "$OUT/S0/env.txt" 2>&1 <<'PY'
import torch, triton
from rl_engine.backends.extension import _C
print("torch", torch.__version__, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
print("_C", _C.__file__)
for name in ("rmsnorm_forward", "rmsnorm_backward_dx", "rmsnorm_backward_dw", "rmsnorm_backward_dw_fused",
             "rope_apply_sm90"):
    print(name, hasattr(_C, name))
PY
cat "$OUT/S0/env.txt"

run_pytest() {  # <step dir> <files...>
  local step=$1; shift
  echo "== $step"
  PYTHONPATH="$RLK" python -m pytest -p no:cacheprovider -rfEs -s -q \
    --junitxml="$OUT/$step/junit.xml" "$@" > "$OUT/$step/tests.txt" 2>&1
  echo "$step rc=$?"
  tail -3 "$OUT/$step/tests.txt"
}
# S1: the row 12 file (44 tests, of which 2 are Hopper-only preprocessor tests).
run_pytest S1 tests/ops/attention/test_qk_rmsnorm_d256.py
# S2: regression: the existing preprocess tests, the row 09 file and the whole norm directory.
run_pytest S2 tests/ops/attention/test_attention_preprocess.py tests/ops/norm

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
