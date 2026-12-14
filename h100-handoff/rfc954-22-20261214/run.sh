#!/usr/bin/env bash
# RFC #954 row 22: build, environment check and the gated RMSNorm tests.
# usage: bash run.sh <RLK> <OUT>
#   RLK  checkout of RL-Kernel at the pinned commit (see README.md)
#   OUT  empty results directory
# Uses the first visible GPU. Set CUDA_VISIBLE_DEVICES before calling it.
set -u
RLK=$(readlink -f "$1")
OUT=$(readlink -f "$2")
mkdir -p "$OUT/S0" "$OUT/S1" "$OUT/S2"
cd "$RLK" || exit 2

# Node-local, run-unique compile caches (a cache on the shared file system races).
C=/tmp/rfc954-$(date +%s)-$$
mkdir -p "$C/triton" "$C/inductor"
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export PYTHONPATH="$RLK"

echo "== S0: build and environment"
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$OUT/S0/gpus-before.txt"
git rev-parse HEAD > "$OUT/S0/head.txt"
git status --porcelain > "$OUT/S0/tree-before.txt"
MAX_JOBS=32 python setup.py build_ext --inplace > "$OUT/S0/build.log" 2>&1
echo "build rc=$?"
python - > "$OUT/S0/env.txt" 2>&1 <<'PY'
import torch, triton
from rl_engine.backends.extension import _C
print("torch", torch.__version__, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
print("_C", _C.__file__)
for name in ("rmsnorm_gated_forward", "rmsnorm_gated_backward", "rmsnorm_forward",
             "rmsnorm_backward_dx", "reduce_rows_fp32_left_fold"):
    print(name, hasattr(_C, name))
PY
cat "$OUT/S0/env.txt"

run_pytest() {  # <step dir> <pytest args...>
  local step=$1; shift
  echo "== $step"
  python -m pytest -p no:cacheprovider -rfEs -s -q --junitxml="$OUT/$step/junit.xml" "$@" \
    > "$OUT/$step/tests.txt" 2>&1
  echo "$step rc=$?"
  tail -3 "$OUT/$step/tests.txt"
}
# S1: the row 22 file (CUDA and Triton families, forward, backward, out_proj chain).
run_pytest S1 tests/ops/norm/test_gdn_gated_rmsnorm.py
# S2: the existing RMSNorm and VJP tests, which share rmsnorm.cu with the new kernels.
# test_registry_dispatches_rms_norm fails on test-qwen38-27b without this change too
# (registry returns the native op); it is deselected here and listed in README.md.
run_pytest S2 tests/ops/norm tests/ops/autograd/test_vjp_fp32.py \
  --deselect tests/ops/norm/test_gdn_gated_rmsnorm.py \
  --deselect tests/ops/norm/test_rms_norm.py::test_registry_dispatches_rms_norm

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
