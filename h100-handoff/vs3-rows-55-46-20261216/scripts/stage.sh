#!/bin/bash
# RFC #1015 (Vidu S3) rows 55 and 46, H100 handoff: the released engine as published against the same engine with
# RL-Kernel attention (row 55), and the attention-backend ablation (row 46), around the released offline CLI on four
# GPUs. Run from the RL-Kernel checkout <RLK> (this branch; it only supplies the scripts). The stage exports the PUBLIC
# head of PR #1182 (which carries #1181, #1180 and the row 23 commit) into a node-local directory and runs the gates from
# it with the native engine's Python, so the checkout is never edited.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> NATIVE_DIR=<DIR> [GPUS=0,1,2,3] bash <RLK>/h100-handoff/vs3-rows-55-46-20261216/scripts/stage.sh g55s|g55|g46
#
# <DIR> (NATIVE_DIR) is the same directory the row 40 package uses (stages p0, w0, e0 of
# h100-handoff/rfc1015-40-native-20261213 build it): <DIR>/model-root, <DIR>/upstream, <DIR>/env.
#
# g55s: 4 GPUs. row 55 gate, Avatar-Mini 4 s (smoke): native x2, RL-Kernel attention x2, RL-Kernel with shadow x1.
# g55:  4 GPUs. row 55 gate, Avatar-Mini 30 s (the same five runs).
# g46:  4 GPUs. row 46 ablation gate, Avatar-Mini 4 s: native, golden, sage_ref x2 (repeat), sage_ref with shadow.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 5 upstream pin mismatch,
#             7 PR commit not available, 96 GPUs busy/missing.
set -u
STAGE=${1:?g55s, g55 or g46}
: "${RLK:?}" "${OUT:?}" "${TAG:?}" "${NATIVE_DIR:?}"
THIS=$RLK/h100-handoff/vs3-rows-55-46-20261216
export RLK
UP=$NATIVE_DIR/upstream; ENVD=$NATIVE_DIR/env; MR=$NATIVE_DIR/model-root
PY=$ENVD/bin/python
PIN=8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85   # released engine, shengshu-ai/Vidu-S3
SHA=fad155935ca779db8253e85da3bfcc0f31d571dc   # PR #1182 head feat/vidu-s3-row46-attention-ablation
BRANCH=feat/vidu-s3-row46-attention-ablation; PR=1182
FORK=${VS3_FORK_URL:-https://github.com/fusheng-ji/RL-Kernel.git}
UPSTREAM=${VS3_UPSTREAM_URL:-https://github.com/RL-Align/RL-Kernel.git}
case $STAGE in
  g55s) GATE=row55_e2e_gate.py; REPORT=e2e_report.json; CLI=(avatar --variant mini --duration 4) ;;
  g55)  GATE=row55_e2e_gate.py; REPORT=e2e_report.json; CLI=(avatar --variant mini --duration 30) ;;
  g46)  GATE=row46_attention_ablation_gate.py; REPORT=ablation_report.json; CLI=(avatar --variant mini --duration 4) ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
for p in "$NATIVE_DIR"; do
  case $(realpath -m "$p")/ in "$(realpath "$RLK")"/*|"$(realpath -m "$OUT")"/*)
    echo "NATIVE_DIR must be outside the checkout and outside OUT"; exit 2 ;; esac
done
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; echo "$NATIVE_DIR"; } > "$RUN/.private"
# (HF_TOKEN is not needed here and is never written to a file)
cd "$RLK"
G="git -c safe.directory=$RLK"
$G status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
$G rev-parse HEAD > "$RUN/scripts_head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

[ -x "$PY" ] || { echo "no env at $ENVD: run stages p0, w0, e0 of the row 40 package first"; exit 2; }
[ -d "$MR" ] || { echo "no model root at $MR: run stage w0 of the row 40 package first"; exit 2; }
[ "$(git -C "$UP" rev-parse HEAD 2>/dev/null)" = "$PIN" ] || { echo "upstream at $UP is not at $PIN: run stage e0 of the row 40 package"; exit 5; }
# the public PR commit: present already, else fetched by branch name from the fork, else by PR ref from upstream
if ! $G cat-file -e "$SHA^{commit}" 2>/dev/null; then
  $G fetch --no-tags "$FORK" "refs/heads/$BRANCH" 2>/dev/null || $G fetch --no-tags "$UPSTREAM" "refs/pull/$PR/head" 2>/dev/null
  $G cat-file -e "$SHA^{commit}" 2>/dev/null || { echo "PR #$PR commit $SHA not available (fetch from fork and upstream failed)"; exit 7; }
fi
echo "$SHA" > "$RUN/pr_head.txt"

GPUS=${GPUS:-0,1,2,3}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
HAVE=$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
[ "$HAVE" = 4 ] && [ "$(tr ',' '\n' <<< "$GPUS" | sort -u | wc -l)" = 4 ] || {
  echo "GPUS=$GPUS: need 4 distinct existing GPU indices, found $HAVE"; exit 96; }
BUSY=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$BUSY" = 0 ] || { echo "GPUS=$GPUS busy ($BUSY compute processes)"; exit 96; }
echo "GPUS=$GPUS idle"
CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3g-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
SRC=$CACHE/src; mkdir -p "$SRC" "$CACHE/tmp"
$G archive "$SHA" | tar -x -C "$SRC"
echo "$CACHE" > "$RUN/.paths"; echo "$SRC" >> "$RUN/.paths"
export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export PYTHONPATH=$SRC PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

t0=$(date +%s)
# Bound 0.25: on Hopper the native kernel is SageAttention (INT8 QK, FP8 PV), so the attention-level distance to the
# BF16 golden attention is larger than on Blackwell (0.05); the distance is reported either way.
"$PY" "$SRC/benchmarks/vidu_s3/$GATE" --upstream "$UP" --model-root "$MR" --out "$RUN/out" \
  --max-rel-l2 0.25 -- "${CLI[@]}" > "$RUN/gate.log" 2>&1
echo "gate rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
date -u +%FT%TZ > "$RUN/end.txt"
cd "$RLK"
$G status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
"$PY" "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
