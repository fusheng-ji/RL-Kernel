#!/usr/bin/env bash
# RFC #954 rows 10 + 11 + 08 + 24 on the test-qwen38-27b tip: build, environment check and the four test files.
# usage: bash run.sh <RLK> <OUT>
#   RLK  checkout of RL-Kernel at the pinned commit (see README.md)
#   OUT  empty results directory
# Uses the first visible GPU. Set CUDA_VISIBLE_DEVICES before calling it.
set -u
RLK=$(readlink -f "$1")
OUT=$(readlink -f "$2")
mkdir -p "$OUT/S0" "$OUT/S1a" "$OUT/S1b"
cd "$RLK" || exit 2

PIN=617b5874b86324a7a7c04c09eb0f9371de6c8062
if [ "$(git rev-parse HEAD)" != "$PIN" ]; then
  echo "pin mismatch: HEAD is $(git rev-parse HEAD), expected $PIN"; exit 3
fi

# Node-local, run-unique compile caches (a cache on the shared file system races).
C=/tmp/rfc954-$(date +%s)-$$
mkdir -p "$C/triton" "$C/inductor"
export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor

FILES="tests/ops/gemm/test_det_gemm_qwen38_shapes.py tests/layers/test_qwen38_27b_ffn.py \
tests/ops/embedding/test_embedding_v248320.py tests/ops/logprob/test_lm_head_selected_logp.py"

echo "== S0: build and environment"
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$OUT/S0/gpus-before.txt"
git rev-parse HEAD > "$OUT/S0/head.txt"
git status --porcelain > "$OUT/S0/tree-before.txt"
KERNEL_ALIGN_DET_GEMM_SM90=1 KERNEL_ALIGN_FORCE_SM90=1 MAX_JOBS=32 \
  python setup.py build_ext --inplace > "$OUT/S0/build.log" 2>&1
echo "build rc=$?"
PYTHONPATH="$RLK" python - > "$OUT/S0/env.txt" 2>&1 <<'PY'
import torch, triton
from rl_engine.backends.extension import _C
print("torch", torch.__version__, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
print("_C", _C.__file__)
print("det_gemm_sm90", _C.det_gemm_sm90_compiled())
for name in ("fused_linear_logp_sm90", "embedding_sm90_forward", "det_gemm_rowwise_fwd_fp32",
             "swiglu_packed_forward", "det_gemm_db_transposed"):
    print(name, hasattr(_C, name))
PY
cat "$OUT/S0/env.txt"

run_pytest() {  # <step dir> [env assignments...]
  local step=$1; shift
  echo "== $step"
  env "$@" PYTHONPATH="$RLK" python -m pytest -p no:cacheprovider -rfEs -s -q \
    --junitxml="$OUT/$step/junit.xml" $FILES > "$OUT/$step/tests.txt" 2>&1
  echo "$step rc=$?"
  tail -3 "$OUT/$step/tests.txt"
}
# S1a: the cuBLASLt no-split-K startup contract is exported, so the cublaslt_nosplitk
# backend runs (Hopper only) next to sm90 and triton.
run_pytest S1a CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
# S1b: no cuBLASLt contract, so the strict entry points use the sm90 backend.
run_pytest S1b RLK_RFC954_STEP=S1b

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
