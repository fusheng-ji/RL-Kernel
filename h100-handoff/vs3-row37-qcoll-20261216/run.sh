#!/bin/bash
# Row 37 audit arm on H100. Usage:
#   one node, 4 GPUs:   bash run.sh <RLKR> <OUT> 1node
#   two nodes x 4 GPUs: run on every node with NODE_RANK=0/1, MASTER_ADDR=<node 0 host>:
#                       NODE_RANK=<n> MASTER_ADDR=<host> bash run.sh <RLKR> <OUT> 2node
# <RLKR> = clean worktree at the handoff's parent commit; <OUT> = result directory.
set -euo pipefail
RLKR=$1; OUT=$2; MODE=${3:-1node}
mkdir -p "$OUT"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$RLKR NCCL_RUNTIME_CONNECT=0
export TMPDIR=/tmp/r37_$$; mkdir -p "$TMPDIR"
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor   # node-local
trap 'rm -rf "$TMPDIR"' EXIT
git -C "$RLKR" log -1 --format='%H %s' > "$OUT/head.txt"; git -C "$RLKR" status --porcelain | wc -l > "$OUT/dirty.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c > "$OUT/gpus.txt"
SCRIPT=$RLKR/benchmarks/vidu_s3/row37_quantized_collectives_audit.py
cd "$TMPDIR"
if [ "$MODE" = 1node ]; then
  for P in 1 2; do   # two separate processes: digests must be equal
    python -m torch.distributed.run --nproc-per-node 4 --master-port $((29560+P)) "$SCRIPT" \
      --tp 1,2,4 --out "$OUT/h100_1x4_proc$P.json" 2>&1 | tee "$OUT/h100_1x4_proc$P.log"
  done
  python - "$OUT" <<'PY'
import json, sys
o = sys.argv[1]
a, b = (json.load(open(f"{o}/h100_1x4_proc{i}.json")) for i in (1, 2))
print("cross-process digests equal:", a["digest"] == b["digest"], a["digest"], b["digest"])
PY
else
  for P in 1 2; do
    python -m torch.distributed.run --nnodes 2 --nproc-per-node 4 --node-rank "$NODE_RANK" \
      --master-addr "${MASTER_ADDR:?}" --master-port $((29570+P)) "$SCRIPT" \
      --tp 1,2,4,8 --out "$OUT/h100_2x4_proc$P.json" 2>&1 | tee "$OUT/h100_2x4_proc$P.log"
  done
fi
