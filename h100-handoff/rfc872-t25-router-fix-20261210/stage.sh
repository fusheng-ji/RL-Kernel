#!/bin/bash
# #872 task 25 strict router fix (fixed-chunk cuBLASLt, D13 revised): one stage in the current
# environment on one H100. Nothing is built.
# usage: bash stage.sh <RLK> <OUT> <TAG> [<the other stage's output dir, for --compare>]
set -u
RLK=$1
OUT=$2/$3
CMP=${4:-}
cd "$RLK"
unset WANDB_API_KEY HF_TOKEN RL_KERNEL_STRICT_MOE_DRY_RUN
export HOME=${HOME:-/root} PYTHONPATH=$RLK TMPDIR=$OUT/tmp TRITON_CACHE_DIR=$OUT/triton
export RLK_GIT_SHA=$(git -c safe.directory="$RLK" rev-parse HEAD)
export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
mkdir -p "$OUT"/tmp
: > "$OUT"/exits.txt
{
  for t in HEAD HEAD:rl_engine HEAD:tests HEAD:scripts; do
    echo "$t $(git -c safe.directory="$RLK" rev-parse $t)"
  done
  echo "status [$(git -c safe.directory="$RLK" status --porcelain | tr '\n' ' ')]"
  python -c 'import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name(), torch.cuda.device_count())'
  python -c 'import vllm; print("vllm", vllm.__version__)' 2>/dev/null
  python -c 'import megatron.core as m, transformer_engine as te; print("megatron", m.__version__, te.__version__)' 2>/dev/null
  python -c 'import miles.utils.replay_base; print("miles replay_base")' 2>/dev/null
} > "$OUT"/env.txt 2> "$OUT"/env.err
HAVE_VLLM=$(grep -c '^vllm ' "$OUT"/env.txt)
HAVE_MEGATRON=$(grep -c '^megatron ' "$OUT"/env.txt)

# T0: strict layer + router tests (row invariance at 64x8 / 2048x128 / 7168x256, chunk boundaries,
# CUDA graph and torch.compile, gradients), plus the Megatron binding where Megatron is installed
TESTS=(tests/backends/cuda/test_strict_moe.py tests/backends/cuda/test_router_projection.py)
[ "$HAVE_MEGATRON" = 1 ] && TESTS+=(tests/integrations/engines/train/megatron/test_megatron_strict_moe.py)
python -m pytest -q -rs -p no:cacheprovider "${TESTS[@]}" > "$OUT"/tests.txt 2>&1
echo "T0 exit=$?" >> "$OUT"/exits.txt

# D: strict-layer digests at 1 / 7 / 64 / 256 / 1024 tokens, compared across environments
python scripts/strict_moe_digest.py --out "$OUT"/digest.json ${CMP:+--compare "$CMP"/digest.json} \
  > "$OUT"/digest.log 2>&1
echo "D exit=$?" >> "$OUT"/exits.txt

if [ "$HAVE_VLLM" = 1 ]; then
  # P1 (eager) and P2 (torch.compile + CUDA graphs) through vLLM
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  M=$OUT/tmp/tiny-qwen3-moe
  python scripts/check_vllm_strict_moe.py --make-model --model "$M" > "$OUT"/p-make.log 2>&1
  python scripts/check_vllm_strict_moe.py --model "$M" --mode eager --out "$OUT"/p1-eager.json \
    > "$OUT"/p1-eager.log 2>&1
  echo "P1 exit=$?" >> "$OUT"/exits.txt
  python scripts/check_vllm_strict_moe.py --model "$M" --mode compiled --out "$OUT"/p2-compiled.json \
    > "$OUT"/p2-compiled.log 2>&1
  echo "P2 exit=$?" >> "$OUT"/exits.txt
fi
if [ "$HAVE_MEGATRON" = 1 ]; then
  # M1: real Megatron MoELayer (TEGroupedMLP, SequentialMLP) and Miles R3 (routing_replay_manager)
  python scripts/check_megatron_strict_moe.py --out "$OUT"/m1-megatron.json > "$OUT"/m1-megatron.log 2>&1
  echo "M1 exit=$?" >> "$OUT"/exits.txt
  # M2: negative control, no contract env: must refuse
  env -u CUBLAS_WORKSPACE_CONFIG -u CUBLASLT_WORKSPACE_SIZE python scripts/check_megatron_strict_moe.py \
    --out "$OUT"/m2-no-contract.json > "$OUT"/m2-no-contract.log 2>&1
  echo "M2 exit=$?" >> "$OUT"/exits.txt
fi
rm -rf "$OUT"/tmp "$OUT"/triton
echo "status after [$(git -c safe.directory="$RLK" status --porcelain | tr '\n' ' ')]" >> "$OUT"/env.txt
cat "$OUT"/exits.txt
