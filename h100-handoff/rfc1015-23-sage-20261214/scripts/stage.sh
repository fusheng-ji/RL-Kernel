#!/bin/bash
# RFC #1015 row 23 (SageAttention audit) H100 handoff: run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> NATIVE_DIR=<DIR> bash <RLK>/h100-handoff/rfc1015-23-sage-20261214/scripts/stage.sh g0
#
# <DIR> (NATIVE_DIR) is the directory of the row 40 handoff: <DIR>/env (CPython 3.14 venv with the
# released engine's SageAttention 2.2.0 and flash-attn wheels) and <DIR>/upstream (released code at the
# pinned commit). Both come from the row 40 stage e0 (no weights are needed here, no network).
#
# g0: 1 GPU (H100). The audit gate twice, each in its own process, then the check.
# GPUS= picks the GPU by nvidia-smi index (default 0); only that one must be idle.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage or no env, 4 run dir exists, 96 GPU busy/missing,
#             97 the GPU is not compute capability 9.0.
set -u
STAGE=${1:?g0}
: "${RLK:?}" "${OUT:?}" "${TAG:?}" "${NATIVE_DIR:?}"
[ "$STAGE" = g0 ] || { echo "unknown stage $STAGE"; exit 2; }
THIS=$RLK/h100-handoff/rfc1015-23-sage-20261214
export RLK
UP=$NATIVE_DIR/upstream; PY=$NATIVE_DIR/env/bin/python
case $(realpath -m "$NATIVE_DIR")/ in "$(realpath "$RLK")"/*|"$(realpath -m "$OUT")"/*)
  echo "NATIVE_DIR must be outside the checkout and outside OUT"; exit 2 ;; esac
[ -x "$PY" ] && [ -d "$UP/.git" ] || { echo "no env / upstream under NATIVE_DIR: run the row 40 stage e0 first"; exit 2; }
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; echo "$NATIVE_DIR"; } > "$RUN/.private"
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
git -c safe.directory="$RLK" rev-parse HEAD > "$RUN/head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

GPUS=${GPUS:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
[ "$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)" = 1 ] || {
  echo "GPUS=$GPUS: need exactly one existing GPU index"; exit 96; }
[ "$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" = 0 ] || {
  echo "GPUS=$GPUS busy"; exit 96; }
CAP=$(nvidia-smi -i "$GPUS" --query-gpu=compute_cap --format=csv,noheader)
echo "GPUS=$GPUS idle, compute_cap $CAP"
[ "$CAP" = "9.0" ] || { echo "not an SM90 GPU"; exit 97; }
CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3s-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
mkdir -p "$CACHE/tmp"
export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
for rep in 0 1; do
  t0=$(date +%s)
  "$PY" "$RLK/benchmarks/vidu_s3/row23_sage_audit.py" --upstream "$UP" --out "$RUN/row23-rep$rep.json" \
    > "$RUN/row23-rep$rep.log" 2>&1
  echo "row23-rep$rep rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
done
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
"$PY" "$THIS/scripts/check.py" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
