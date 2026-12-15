#!/bin/bash
# RFC #1015 (Vidu S3) H100 handoff, rows 30 and 37: run from the RL-Kernel checkout <RLK> (the checkout
# of this branch; it only supplies these scripts). Each stage exports the PUBLIC head of one PR branch
# into a node-local directory, builds _C there and runs from it, so the checkout is never edited.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> bash <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/stage.sh r30
#   RLK=<RLK> OUT=<OUT> TAG=<tag> [GPUS=0,1] bash <RLK>/h100-handoff/vs3-rows-30-37-20261215/scripts/stage.sh r37
#
# r30: 1 GPU. PR #1167 head (row 30, T5Gemma caption contract): pytest, then the gate in two separate
#      processes (tiny random-weight encoder placement / cache arms + random 3584 -> 4096 projection) and a digest compare.
# r37: 1 or 2 GPUs. PR #1164 head (row 37, quantized-collectives audit arm): CPU pytest, then the audit in two
#      separate processes with one rank per GPU: GPUS=0,1 covers TP 1 and 2, GPUS=0 covers TP 1 only.
# No weights, no network except the git fetch of a missing PR commit. Exit codes: 0 stage ran (verdict in
# <run>/verdict.txt), 2 usage, 4 run dir exists, 7 PR commit not available, 96 GPUs busy/missing.
set -u
STAGE=${1:?r30 or r37}
: "${RLK:?}" "${OUT:?}" "${TAG:?}"
THIS=$RLK/h100-handoff/vs3-rows-30-37-20261215
export RLK
R30_SHA=8232936a57b8c8db5defffbc6b5ba8c1624fe2ad   # PR #1167 head feat/vidu-s3-row30-t5gemma-caption
R37_SHA=a3d9b51b82a084eec90bae93453752094bd33aeb   # PR #1164 head feat/vidu-s3-row37-qcoll
FORK=${VS3_FORK_URL:-https://github.com/fusheng-ji/RL-Kernel.git}
UPSTREAM=${VS3_UPSTREAM_URL:-https://github.com/RL-Align/RL-Kernel.git}
case $STAGE in
  r30) SHA=$R30_SHA; BRANCH=feat/vidu-s3-row30-t5gemma-caption; PR=1167; GPUS=${GPUS:-0} ;;
  r37) SHA=$R37_SHA; BRANCH=feat/vidu-s3-row37-qcoll; PR=1164; GPUS=${GPUS:-0,1} ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
NGPU=$(tr ',' '\n' <<< "$GPUS" | sort -u | wc -l)
case $NGPU in 1|2) ;; *) echo "GPUS must name 1 or 2 GPUs"; exit 2 ;; esac
[ "$STAGE" = r30 ] && [ "$NGPU" != 1 ] && { echo "r30 uses exactly 1 GPU"; exit 2; }
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; } > "$RUN/.private"
cd "$RLK"
G="git -c safe.directory=$RLK"
$G status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
$G rev-parse HEAD > "$RUN/scripts_head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

# the public PR commit: present already, else fetched by branch name from the fork, else by PR ref from upstream
if ! $G cat-file -e "$SHA^{commit}" 2>/dev/null; then
  $G fetch --no-tags "$FORK" "refs/heads/$BRANCH" 2>/dev/null || $G fetch --no-tags "$UPSTREAM" "refs/pull/$PR/head" 2>/dev/null
  $G cat-file -e "$SHA^{commit}" 2>/dev/null || { echo "PR #$PR commit $SHA not available (fetch from fork and upstream failed)"; exit 7; }
fi
echo "$SHA" > "$RUN/pr_head.txt"

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
HAVE=$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
[ "$HAVE" = "$NGPU" ] || { echo "GPUS=$GPUS: need $NGPU distinct existing GPU indices, found $HAVE"; exit 96; }
BUSY=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$BUSY" = 0 ] || { echo "GPUS=$GPUS busy ($BUSY compute processes)"; exit 96; }
echo "GPUS=$GPUS idle ($NGPU GPU)"
CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
SRC=$CACHE/src; mkdir -p "$SRC" "$CACHE/tmp"
$G archive "$SHA" | tar -x -C "$SRC"
echo "$CACHE" > "$RUN/.paths"; echo "$SRC" >> "$RUN/.paths"
export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export PYTHONPATH=$SRC PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NCCL_RUNTIME_CONNECT=0
cd "$SRC"

t() {  # t <name> <cmd...>
  local n=$1; shift; local s=$(date +%s)
  "$@" > "$RUN/$n.log" 2>&1
  echo "$n rc=$? seconds=$(( $(date +%s) - s ))" | tee -a "$RUN/rc.txt"
}
env_report() {
  python - <<'PY'
import torch, triton, transformers
from rl_engine.backends.extension import _EXT_AVAILABLE
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)
print("gpu", torch.cuda.get_device_name(), "cc", ".".join(map(str, torch.cuda.get_device_capability())))
print("count", torch.cuda.device_count())
print("ext", _EXT_AVAILABLE)
PY
}
t build env MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace
env_report | tee "$RUN/env.txt"

case $STAGE in
r30)
  t pytest python -m pytest -p no:cacheprovider -q -rfEs tests/models/vidu_s3/test_vs3_t5gemma_caption.py
  G30=benchmarks/vidu_s3/row30_t5gemma_caption_gate.py
  t gate_a python $G30 --device cuda --out "$RUN/gate_a.json"
  t gate_b python $G30 --device cuda --out "$RUN/gate_b.json"
  t compare python $G30 --compare "$RUN/gate_a.json" "$RUN/gate_b.json"
  ;;
r37)
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 t pytest python -m pytest -p no:cacheprovider -q -rfEs \
    tests/models/vidu_s3/test_vs3_row37_quantized_collectives.py
  for P in 1 2; do
    t proc$P python -m torch.distributed.run --nproc-per-node "$NGPU" --master-port $((29540 + P + RANDOM % 200 * 2)) \
      benchmarks/vidu_s3/row37_quantized_collectives_audit.py --out "$RUN/proc$P.json" --tp 1,2
  done
  ;;
esac

date -u +%FT%TZ > "$RUN/end.txt"
cd "$RLK"
$G status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
