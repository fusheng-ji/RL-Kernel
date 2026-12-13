#!/usr/bin/env bash
# RFC #954 rows 21 + 23 (and the rows 18-20 file at the same pin): environment check and the GDN tests.
# usage: bash run.sh <RLK> <OUT>
#   RLK  checkout of RL-Kernel at the pinned commit (see README.md)
#   OUT  empty results directory
# Uses the first visible GPU. Set CUDA_VISIBLE_DEVICES before calling it.
# The operators are Triton kernels, so nothing is compiled here.
set -u
RLK=$(readlink -f "$1")
OUT=$(readlink -f "$2")
mkdir -p "$OUT/S0" "$OUT/S1" "$OUT/S2" "$OUT/S3"
cd "$RLK" || exit 2

# Node-local, run-unique compile caches (a cache on the shared file system races).
C=/tmp/rfc954-$(date +%s)-$$
mkdir -p "$C/triton" "$C/inductor"
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export PYTHONPATH="$RLK"

echo "== S0: environment"
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$OUT/S0/gpus-before.txt"
git rev-parse HEAD > "$OUT/S0/head.txt"
git status --porcelain > "$OUT/S0/tree-before.txt"
python - > "$OUT/S0/env.txt" 2>&1 <<'PY'
import torch, triton
print("torch", torch.__version__, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
import rl_engine
from rl_engine.ops.linear_attn import (causal_conv1d_sequence, gated_delta_rule_recurrent,
                                       gdn_gates, gdn_qk_l2norm)
from rl_engine.reference.linear_attn.fp64_autograd import gated_delta_rule_fp64_autograd
print("rl_engine", rl_engine.__file__)
print("operators and fp64 oracle importable True")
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
# S1: rows 21 and 23 at Qwen3.8-27B geometry (backward, state lifecycle).
run_pytest S1 tests/ops/linear_attn/test_gdn_qwen38_27b_backward_state.py
# S2: rows 18-20 at the same geometry (forward invariances).
run_pytest S2 tests/ops/linear_attn/test_gdn_qwen38_27b.py
# S3: every other GDN test in the tree (#919 and #1113 operator tests, CPU references).
run_pytest S3 tests/ops/linear_attn tests/reference/linear_attn \
  --deselect tests/ops/linear_attn/test_gdn_qwen38_27b.py \
  --deselect tests/ops/linear_attn/test_gdn_qwen38_27b_backward_state.py

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
