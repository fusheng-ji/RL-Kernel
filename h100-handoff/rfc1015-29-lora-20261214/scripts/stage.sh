#!/bin/bash
# RFC #1015 row 29 (LoRA adapter contract) H100 handoff: run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> [META_DIR=<dir>] bash <RLK>/h100-handoff/rfc1015-29-lora-20261214/scripts/stage.sh m0|l0
#
# m0: no GPU. fetch + verify the two small public index files into <META_DIR> (53 KB, no weights).
# l0: 1 GPU (H100). pytest tests/models/vidu_s3/test_vs3_lora.py (CPU), then the row 29 gate twice, each in
#     its own process (with --checkpoint <META_DIR>/avatar-mini/backbone/bf16 when META_DIR is set, else
#     without: the target-set comparison with the released index is then skipped, the check says which).
# GPUS= picks the GPU by nvidia-smi index (default 0); only that one must be idle.
# Env: the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with `python` on PATH.
#      Install nothing; `_C` need not be built (the gate and its tests import none of it).
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPU busy/missing,
#             97 the GPU is not compute capability 9.0.
set -u
STAGE=${1:?m0 or l0}
: "${RLK:?}" "${OUT:?}" "${TAG:?}"
case $STAGE in m0|l0) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
THIS=$RLK/h100-handoff/rfc1015-29-lora-20261214
export RLK
META=${META_DIR:-}
if [ -n "$META" ]; then
  case $(realpath -m "$META")/ in "$(realpath "$RLK")"/*|"$(realpath -m "$OUT")"/*)
    echo "META_DIR must be outside the checkout and outside OUT"; exit 2 ;; esac
fi
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; echo "$META"; } > "$RUN/.private"
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
git -c safe.directory="$RLK" rev-parse HEAD > "$RUN/head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

if [ "$STAGE" = m0 ]; then
  [ -n "$META" ] || { echo "m0 needs META_DIR"; exit 2; }
  python3 "$THIS/scripts/fetch.py" "$META" > "$RUN/fetch.log" 2>&1
  echo "fetch rc=$?" | tee "$RUN/rc.txt"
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
  CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3l-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
  trap 'rm -rf "$CACHE"' EXIT
  mkdir -p "$CACHE/tmp"
  export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
  export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$RLK HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  CK=(); MODE=noindex
  if [ -n "$META" ]; then
    python3 "$THIS/scripts/fetch.py" --verify-only "$META" > "$RUN/meta_verify.log" 2>&1 \
      && { CK=(--checkpoint "$META/avatar-mini/backbone/bf16"); MODE=index; } \
      || echo "META_DIR does not verify: running without the index comparison"
  fi
  echo "$MODE" > "$RUN/mode.txt"
  t0=$(date +%s)
  python -m pytest -p no:cacheprovider -q tests/models/vidu_s3/test_vs3_lora.py > "$RUN/pytest.log" 2>&1
  echo "pytest rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  for rep in 0 1; do
    t0=$(date +%s)
    python benchmarks/vidu_s3/row29_lora_gate.py "${CK[@]}" --out "$RUN/row29-rep$rep.json" > "$RUN/row29-rep$rep.log" 2>&1
    echo "row29-rep$rep rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  done
  python -c "import torch,triton;print('torch',torch.__version__,'triton',triton.__version__)" > "$RUN/env.txt" 2>&1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python3 "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
