#!/bin/bash
# #872 task 25 router row invariance: one stage in the current environment on one H100.
# usage: bash stage.sh <RLK> <OUT> <TAG> [<compare.json>]
set -u
RLK=$1
OUT=$2/$3
CMP=${4:-}
cd "$RLK"
unset WANDB_API_KEY HF_TOKEN RL_KERNEL_STRICT_MOE_DRY_RUN
export PYTHONPATH=$RLK TMPDIR=$OUT/tmp TRITON_CACHE_DIR=$OUT/triton
export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
mkdir -p "$OUT"/tmp
{
  for t in HEAD HEAD:rl_engine HEAD:tests HEAD:scripts; do
    echo "$t $(git -c safe.directory="$RLK" rev-parse $t)"
  done
  echo "status [$(git -c safe.directory="$RLK" status --porcelain | tr '\n' ' ')]"
  python -c 'import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name(), torch.cuda.device_count())' 2> "$OUT"/env.err
} > "$OUT"/env.txt
python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_strict_moe.py -k rows_do_not_depend \
  > "$OUT"/repro.txt 2>&1
echo "repro exit=$?" >> "$OUT"/exits.txt
python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_router_projection.py > "$OUT"/tests.txt 2>&1
echo "tests exit=$?" >> "$OUT"/exits.txt
python scripts/check_router_row_invariance.py --out "$OUT"/rowinv.json ${CMP:+--compare "$CMP"} \
  > "$OUT"/rowinv.log 2>&1
echo "probe exit=$?" >> "$OUT"/exits.txt
rm -rf "$OUT"/tmp "$OUT"/triton
cat "$OUT"/exits.txt
