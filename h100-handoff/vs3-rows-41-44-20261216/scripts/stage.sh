#!/bin/bash
# RFC #1015 (Vidu S3) H100 handoff, rows 41 (replay provider) and 44 (update / sync loop): run from the RL-Kernel
# checkout <RLK> (the checkout of this branch; it only supplies these scripts). The stage exports the PUBLIC head of
# PR #1179 (which carries #1178 and the row 29 / row 05 commits below it) into a node-local directory, builds _C
# there and runs from it, so the checkout is never edited.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> [GPUS=0] bash <RLK>/h100-handoff/vs3-rows-41-44-20261216/scripts/stage.sh r4144
#
# r4144: 1 GPU. Build (_C for the visible arch), pytest (LoRA contract, profile, replay provider, update loop),
#        the row 41 gate in two separate processes, the row 44 gate at 10 steps in two separate processes and at
#        100 steps once. Synthetic random weights, no network (except the git fetch of a missing PR commit).
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 7 PR commit not available,
#             96 GPU busy/missing.
set -u
STAGE=${1:?r4144}
: "${RLK:?}" "${OUT:?}" "${TAG:?}"
[ "$STAGE" = r4144 ] || { echo "unknown stage $STAGE"; exit 2; }
THIS=$RLK/h100-handoff/vs3-rows-41-44-20261216
export RLK
SHA=b414552defc9bb2174fa7be8bb1512c128ab9104   # PR #1179 head feat/vidu-s3-row44-update-sync
BRANCH=feat/vidu-s3-row44-update-sync; PR=1179
FORK=${VS3_FORK_URL:-https://github.com/fusheng-ji/RL-Kernel.git}
UPSTREAM=${VS3_UPSTREAM_URL:-https://github.com/RL-Align/RL-Kernel.git}
GPUS=${GPUS:-0}
[ "$(tr ',' '\n' <<< "$GPUS" | sort -u | wc -l)" = 1 ] || { echo "r4144 uses exactly 1 GPU"; exit 2; }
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
[ "$HAVE" = 1 ] || { echo "GPUS=$GPUS: need 1 existing GPU index, found $HAVE"; exit 96; }
BUSY=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$BUSY" = 0 ] || { echo "GPUS=$GPUS busy ($BUSY compute processes)"; exit 96; }
echo "GPUS=$GPUS idle"
CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
SRC=$CACHE/src; mkdir -p "$SRC" "$CACHE/tmp"
$G archive "$SHA" | tar -x -C "$SRC"
echo "$CACHE" > "$RUN/.paths"; echo "$SRC" >> "$RUN/.paths"
export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export PYTHONPATH=$SRC PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# the H100 host CPU made CPU-fixture pytest non-reproducible at the default thread count (row 45, round 1)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$SRC"

t() {  # t <name> <cmd...>
  local n=$1; shift; local s=$(date +%s)
  "$@" > "$RUN/$n.log" 2>&1
  echo "$n rc=$? seconds=$(( $(date +%s) - s ))" | tee -a "$RUN/rc.txt"
}
env_report() {
  python - <<'PY'
import torch, triton
from rl_engine.backends.extension import _EXT_AVAILABLE
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(), "cc", ".".join(map(str, torch.cuda.get_device_capability())))
print("count", torch.cuda.device_count())
print("ext", _EXT_AVAILABLE)
PY
}
t build env MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace
env_report | tee "$RUN/env.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c > "$RUN/gpus.txt"

t pytest python -m pytest -p no:cacheprovider -q -rfEs tests/models/vidu_s3/test_vs3_lora.py \
  tests/models/vidu_s3/test_vs3_profile.py tests/models/vidu_s3/test_vs3_replay_provider.py \
  tests/models/vidu_s3/test_vs3_update_loop.py
for P in 1 2; do
  t g41_p$P python benchmarks/vidu_s3/row41_replay_provider_gate.py --out "$RUN/g41_p$P.json"
done
for P in 1 2; do
  t g44n10_p$P env ROW44_STEPS=10 python benchmarks/vidu_s3/row44_update_sync_gate.py --out "$RUN/g44n10_p$P.json"
done
t g44n100 env ROW44_STEPS=100 python benchmarks/vidu_s3/row44_update_sync_gate.py --out "$RUN/g44n100.json"

date -u +%FT%TZ > "$RUN/end.txt"
cd "$RLK"
$G status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python "$THIS/scripts/check.py" r4144 "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage r4144 done: $RUN"
