#!/bin/bash
# RFC #1015 row 54 (full 29-layer Avatar-Pro gate) H100 handoff: run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> WEIGHTS_DIR=<dir> bash <RLK>/h100-handoff/vs3-row-54-20261216/scripts/stage.sh w54|f54
#
# w54: no GPU. download + verify the 59 public files of avatar-pro/backbone/bf16 (247.4 GiB = 266 GB, no token) into
#      <WEIGHTS_DIR>: size and SHA-256 of every file. Rerun-safe: a verified file is kept, a half file is resumed.
# f54: 4 H100 of ONE node (80 GB each). Size-check the weights, pytest the three row 54 test files, then the gate
#      REPEATS times (default 2), each in its own process: 29 blocks spread over the 4 cards (8 / 7 / 7 / 7 blocks),
#      golden + strict arms, 8 runs.
# GPUS= lists the GPU indices by nvidia-smi index (default 0,1,2,3); each one must exist, be idle and be compute
#      capability 9.0. REPEATS= (default 2). PYTORCH_CUDA_ALLOC_CONF is left as set in the environment.
# Env: the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with `python` on PATH.
#      Install nothing; `_C` need not be built (the gate imports none of it).
# Out of memory on a card is a FINDING (check.py prints it): keep the logs, do not rerun with other settings.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPU busy/missing,
#             97 a GPU is not compute capability 9.0.
set -u
STAGE=${1:?w54 or f54}
: "${RLK:?}" "${OUT:?}" "${TAG:?}" "${WEIGHTS_DIR:?}"
case $STAGE in w54|f54) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
THIS=$RLK/h100-handoff/vs3-row-54-20261216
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

if [ "$STAGE" = w54 ]; then
  t0=$(date +%s)
  python3 "$THIS/scripts/fetch.py" "$WEIGHTS_DIR" > "$RUN/fetch.log" 2>&1
  echo "fetch rc=$? seconds=$(( $(date +%s) - t0 ))" | tee "$RUN/rc.txt"
else
  GPUS=${GPUS:-0,1,2,3}
  REPEATS=${REPEATS:-2}
  NG=$(tr ',' '\n' <<< "$GPUS" | wc -l)
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
  for g in $(tr ',' ' ' <<< "$GPUS"); do
    [ "$(nvidia-smi -i "$g" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)" = 1 ] || {
      echo "GPUS=$GPUS: GPU $g does not exist"; exit 96; }
    [ "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" = 0 ] || {
      echo "GPU $g busy"; exit 96; }
    CAP=$(nvidia-smi -i "$g" --query-gpu=compute_cap --format=csv,noheader)
    echo "GPU $g idle, compute_cap $CAP"
    # VS3_DRY_RUN=1 (B200 dry run only) lets the stage run on another GPU; check.py then fails its sm90 gate.
    [ "$CAP" = "9.0" ] || [ "${VS3_DRY_RUN:-}" = 1 ] || { echo "GPU $g is not an SM90 GPU"; exit 97; }
  done
  CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3f54-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
  trap 'rm -rf "$CACHE"' EXIT
  mkdir -p "$CACHE/tmp"
  export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
  export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$RLK HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  t0=$(date +%s)
  python3 "$THIS/scripts/fetch.py" --verify-only --size-only "$WEIGHTS_DIR" > "$RUN/weights_verify.log" 2>&1
  echo "weights-verify rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  t0=$(date +%s)
  python -m pytest -p no:cacheprovider -q tests/models/vidu_s3/test_vs3_full_pro_gate.py \
    tests/models/vidu_s3/test_vs3_layer_placement.py tests/models/vidu_s3/test_vs3_expert_mlp_lean.py \
    > "$RUN/pytest.log" 2>&1
  echo "pytest rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  for rep in $(seq 0 $(( REPEATS - 1 ))); do
    t0=$(date +%s)
    python benchmarks/vidu_s3/row54_full_pro_gate.py --weights "$WEIGHTS_DIR" --gpus "$NG" \
      --out "$RUN/row54-rep$rep.json" > "$RUN/row54-rep$rep.log" 2>&1
    echo "row54-rep$rep rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  done
  python -c "import torch,triton;print('torch',torch.__version__,'triton',triton.__version__)" > "$RUN/env.txt" 2>&1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python3 "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
