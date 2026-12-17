#!/bin/bash
# Vidu S3 shared trajectory contract (RFC #1015 stack) H100 handoff: run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> WEIGHTS_DIR=<dir> bash <RLK>/h100-handoff/vs3-traj-contract-20261217/scripts/stage.sh w0|c0
#
# w0: no GPU. download + verify the 8 public files of avatar-mini/backbone/bf16 (38 GB, no token) into
#     <WEIGHTS_DIR> (as in the row 53 handoff; skip it if those files are still on disk: c0 re-verifies).
# c0: 1 GPU (H100, 80 GB). re-verify the weights, pytest (2 CPU test files), the contract tool on the full
#     24-layer Avatar-Mini (golden + strict arms), then a fresh-process re-capture of both references.
# GPUS= picks the GPU by nvidia-smi index (default 0); only that one must be idle.
# Env: the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with `python` on PATH.
#      Install nothing; `_C` need not be built.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPU busy/missing,
#             97 the GPU is not compute capability 9.0.
set -u
STAGE=${1:?w0 or c0}
: "${RLK:?}" "${OUT:?}" "${TAG:?}" "${WEIGHTS_DIR:?}"
case $STAGE in w0|c0) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
THIS=$RLK/h100-handoff/vs3-traj-contract-20261217
export RLK
case $(realpath -m "$WEIGHTS_DIR")/ in "$(realpath "$RLK")"/*|"$(realpath -m "$OUT")"/*)
  echo "WEIGHTS_DIR must be outside the checkout and outside OUT"; exit 2 ;; esac
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; echo "$WEIGHTS_DIR"; } > "$RUN/.private"
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
git -c safe.directory="$RLK" rev-parse HEAD > "$RUN/head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

if [ "$STAGE" = w0 ]; then
  t0=$(date +%s)
  python3 "$THIS/scripts/fetch.py" "$WEIGHTS_DIR" > "$RUN/fetch.log" 2>&1
  echo "fetch rc=$? seconds=$(( $(date +%s) - t0 ))" | tee "$RUN/rc.txt"
else
  GPUS=${GPUS:-0}
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
  [ "$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)" = 1 ] || {
    echo "GPUS=$GPUS: need exactly one existing GPU index"; exit 96; }
  [ "$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" = 0 ] || {
    echo "GPUS=$GPUS busy"; exit 96; }
  CAP=$(nvidia-smi -i "$GPUS" --query-gpu=compute_cap --format=csv,noheader)
  echo "GPUS=$GPUS idle, compute_cap $CAP"
  # VS3_DRY_RUN=1 (B200 dry run only) lets the stage run on another GPU; check.py then fails its sm90 gate.
  [ "$CAP" = "9.0" ] || [ "${VS3_DRY_RUN:-}" = 1 ] || { echo "not an SM90 GPU"; exit 97; }
  CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3c-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
  trap 'rm -rf "$CACHE"' EXIT
  mkdir -p "$CACHE/tmp"
  export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
  export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$RLK HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  t0=$(date +%s)
  python3 "$THIS/scripts/fetch.py" --verify-only "$WEIGHTS_DIR" > "$RUN/weights_verify.log" 2>&1
  echo "weights-verify rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  t0=$(date +%s)
  python -m pytest -p no:cacheprovider -q tests/models/vidu_s3/test_vs3_trajectory_contract_live.py \
    tests/models/vidu_s3/test_vs3_streaming_replay.py > "$RUN/pytest.log" 2>&1
  echo "pytest rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  # trajectory artifacts (weight-derived digests and tensors) stay under private/: never collected
  ART=$RUN/private/contract
  t0=$(date +%s)
  python tools/validation/models/vidu_s3_trajectory_contract.py --weights "$WEIGHTS_DIR" \
    --output "$ART" > "$RUN/contract.log" 2>&1
  echo "contract rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  t0=$(date +%s)
  python tools/validation/models/vidu_s3_trajectory_contract.py --weights "$WEIGHTS_DIR" \
    --output "$ART" --check-against "$ART" > "$RUN/fresh.log" 2>&1
  echo "fresh rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  for f in report.json fresh-process.json; do [ -f "$ART/$f" ] && cp "$ART/$f" "$RUN/$f"; done
  python -c "import torch,triton;print('torch',torch.__version__,'triton',triton.__version__)" > "$RUN/env.txt" 2>&1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python3 "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
