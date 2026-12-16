#!/bin/bash
# RFC #1015 row 04 (operator provenance trace) H100 handoff: run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> bash <RLK>/h100-handoff/rfc1015-04-trace-20261216/scripts/stage.sh g0
#
# g0: 1 GPU (H100). build `_C` for the visible GPU in the checkout (the strict Pro MoE needs
#     `vidu_router_topk`), env report, pytest tests/models/vidu_s3/test_vs3_operator_trace.py (11 CPU
#     tests), then the row 04 gate twice, each in its own process. No weights, no network, no token.
# GPUS= picks the GPU by nvidia-smi index (default 0); only that one must be idle.
# Env: the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1, nvcc and ninja on
#      PATH) with `python` on PATH. The build writes only untracked build outputs into <RLK>.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPU busy/missing,
#             97 the GPU is not compute capability 9.0.
set -u
STAGE=${1:?g0}
: "${RLK:?}" "${OUT:?}" "${TAG:?}"
[ "$STAGE" = g0 ] || { echo "unknown stage $STAGE"; exit 2; }
THIS=$RLK/h100-handoff/rfc1015-04-trace-20261216
export RLK
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
case $(realpath -m "$OUT")/ in "$(realpath "$RLK")"/*) echo "OUT must be outside the checkout"; exit 2 ;; esac
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; } > "$RUN/.private"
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
CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3g-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
mkdir -p "$CACHE/tmp"
export TMPDIR=$CACHE/tmp TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$RLK HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
git -c safe.directory="$RLK" rev-parse HEAD > "$RUN/head.txt"
date -u +%FT%TZ > "$RUN/start.txt"
t0=$(date +%s)
TRITON_CACHE_DIR=$CACHE/triton-build MAX_JOBS=${MAX_JOBS:-16} python setup.py build_ext --inplace > "$RUN/build.log" 2>&1
echo "build rc=$? seconds=$(( $(date +%s) - t0 ))" | tee "$RUN/rc.txt"
python - > "$RUN/env.txt" 2>&1 <<'PY'
import os, torch, triton
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(), "cc", ".".join(map(str, torch.cuda.get_device_capability())))
rlk = os.path.realpath(os.environ["RLK"]) + os.sep
print("ext", bool(_EXT_AVAILABLE), "in_tree", bool(_EXT_AVAILABLE) and os.path.realpath(_C.__file__).startswith(rlk))
print("router_topk", bool(_EXT_AVAILABLE) and hasattr(_C, "vidu_router_topk"))
PY
t0=$(date +%s)
TRITON_CACHE_DIR=$CACHE/triton-pytest python -m pytest -p no:cacheprovider -q tests/models/vidu_s3/test_vs3_operator_trace.py > "$RUN/pytest.log" 2>&1
echo "pytest rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
for rep in 0 1; do
  t0=$(date +%s)
  TRITON_CACHE_DIR=$CACHE/triton-gate$rep python benchmarks/vidu_s3/row04_operator_trace_gate.py \
    --out "$RUN/row04-rep$rep.json" > "$RUN/row04-rep$rep.log" 2>&1
  echo "row04-rep$rep rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
done
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python3 "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
