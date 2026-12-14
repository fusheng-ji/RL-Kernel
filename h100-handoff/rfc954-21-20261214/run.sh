#!/usr/bin/env bash
# RFC #954 row 21: build, environment check and the GDN backward tests.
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
for name in ("gdn_recurrence_backward", "gdn_conv_backward", "gdn_gates_l2norm_backward",
             "gdn_recurrence_token_serial", "gdn_gates_l2norm", "causal_conv1d_packed_forward",
             "reduce_rows_fp32_left_fold"):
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
# S1: the row 21 backward files (conv / gates / L2 and recurrence: FP64 autograd, reproducibility,
# checkpoint-interval independence, per-sequence invariance, L1 size) and their Triton ports.
run_pytest S1 tests/ops/linear_attn/test_gdn_backward_conv_gates.py \
  tests/ops/linear_attn/test_gdn_backward_recurrence.py \
  tests/ops/linear_attn/test_gdn_backward_triton.py
# S2: the forward tests of rows 18-20 and the state contract, which the backward builds on.
run_pytest S2 tests/ops/linear_attn \
  --deselect tests/ops/linear_attn/test_gdn_backward_conv_gates.py \
  --deselect tests/ops/linear_attn/test_gdn_backward_recurrence.py \
  --deselect tests/ops/linear_attn/test_gdn_backward_triton.py

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
