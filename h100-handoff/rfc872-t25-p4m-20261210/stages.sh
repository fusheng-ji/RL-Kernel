#!/bin/bash
# #872 task 25 P4 (Megatron side): stages M0-M3a, run inside the Miles image on one H100.
# usage: bash stages.sh <RLK> <OUT>
set -u
RLK=$1
OUT=$2
cd "$RLK"
unset WANDB_API_KEY HF_TOKEN
export HOME=/root TMPDIR=$OUT/tmp TRITON_CACHE_DIR=$OUT/triton PYTHONPATH=$RLK
export RLK_GIT_SHA=$(git -c safe.directory="$RLK" rev-parse HEAD)
mkdir -p "$OUT"/M0 "$OUT"/M1 "$OUT"/M2 "$OUT"/M3 "$OUT"/tmp
LT=(CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1)
: > "$OUT"/exits.txt

# M0: identity, tests under the contract env
{
  for t in HEAD HEAD:rl_engine HEAD:tests HEAD:scripts; do
    echo "$t $(git -c safe.directory="$RLK" rev-parse $t)"
  done
  echo "status [$(git -c safe.directory="$RLK" status --porcelain | tr '\n' ' ')]"
  echo "dry_run=${RL_KERNEL_STRICT_MOE_DRY_RUN:-unset}"
  python -c 'import torch, megatron.core, transformer_engine as te; print(torch.__version__, torch.version.cuda, megatron.core.__version__, te.__version__, torch.cuda.get_device_name(), torch.cuda.device_count())' 2> "$OUT"/M0/env.err
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
} > "$OUT"/M0/env.txt
env "${LT[@]}" python -m pytest -q -rs -p no:cacheprovider \
  tests/integrations/engines/train/megatron/test_megatron_strict_moe.py tests/backends/cuda/test_strict_moe.py \
  > "$OUT"/M0/tests.txt 2>&1
echo "M0 exit=$?" >> "$OUT"/exits.txt

# M1: real Megatron MoELayer (TEGroupedMLP and SequentialMLP), contract env
env "${LT[@]}" python scripts/check_megatron_strict_moe.py --out "$OUT"/M1/megatron.json > "$OUT"/M1/megatron.log 2>&1
echo "M1 exit=$?" >> "$OUT"/exits.txt

# M2: negative control, no contract env: must refuse
python scripts/check_megatron_strict_moe.py --out "$OUT"/M2/no-contract.json > "$OUT"/M2/no-contract.log 2>&1
echo "M2 exit=$?" >> "$OUT"/exits.txt

# M3a: strict-layer digests in the Miles image
env "${LT[@]}" python scripts/strict_moe_digest.py --out "$OUT"/M3/digest-miles.json > "$OUT"/M3/digest-miles.log 2>&1
echo "M3a exit=$?" >> "$OUT"/exits.txt
cat "$OUT"/exits.txt
