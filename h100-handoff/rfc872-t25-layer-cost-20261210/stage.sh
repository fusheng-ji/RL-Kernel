#!/bin/bash
# #872 task 25 strict MoE layer cost: one stage in the P4 vLLM env on one H100. Nothing is built.
# usage: bash stage.sh <RLK> <OUT> <TAG>
set -u
RLK=$1
OUT=$2/$3
cd "$RLK"
unset WANDB_API_KEY HF_TOKEN RL_KERNEL_STRICT_MOE_DRY_RUN CUBLAS_WORKSPACE_CONFIG CUBLASLT_WORKSPACE_SIZE
export HOME=${HOME:-/root} PYTHONPATH=$RLK TMPDIR=$OUT/tmp TRITON_CACHE_DIR=$OUT/triton
mkdir -p "$OUT"/tmp
: > "$OUT"/exits.txt
{
  for t in HEAD HEAD:rl_engine HEAD:scripts; do
    echo "$t $(git -c safe.directory="$RLK" rev-parse $t)"
  done
  echo "status [$(git -c safe.directory="$RLK" status --porcelain | tr '\n' ' ')]"
  python -c 'import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name(), torch.cuda.device_count())'
  python -c 'import vllm; print("vllm", vllm.__version__)' 2>/dev/null
} > "$OUT"/env.txt 2> "$OUT"/env.err

# L1: contract env, all three arms (strict, vLLM fused_moe, torch reference)
CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 python scripts/bench_strict_moe_layer.py \
  --out "$OUT"/l1-contract.json > "$OUT"/l1-contract.log 2>&1
echo "L1 exit=$?" >> "$OUT"/exits.txt
# L2: default env (what native rollout runs in), vLLM and torch arms only
python scripts/bench_strict_moe_layer.py --skip-strict --out "$OUT"/l2-default.json > "$OUT"/l2-default.log 2>&1
echo "L2 exit=$?" >> "$OUT"/exits.txt
rm -rf "$OUT"/tmp "$OUT"/triton
echo "status after [$(git -c safe.directory="$RLK" status --porcelain | tr '\n' ' ')]" >> "$OUT"/env.txt
cat "$OUT"/exits.txt
