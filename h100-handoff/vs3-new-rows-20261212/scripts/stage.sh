#!/bin/bash
# RFC #1015 (Vidu S3) H100 handoff, new rows + combined stack: run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/stage.sh w0
#   RLK=<RLK> OUT=<OUT> TAG=<tag> [VS3_WEIGHTS=<WEIGHTS>] bash <RLK>/h100-handoff/vs3-new-rows-20261212/scripts/stage.sh s0|s1|s2|a1
#
# w0: no GPU. fetch + verify 29 Vidu S3 files (76.6 GB) into <WEIGHTS>.
# s0: 1 GPU.  build _C for the visible GPU, env check, pytest (tests/models/vidu_s3 + MoE route plan).
# s1: 1 GPU.  every single-GPU row gate: 03, 06/07, 09-20, 26, 27, 28, 39.
# a1: 1 GPU.  ablation rows 48, 49, 50: each script twice in separate processes (row 48 real block 1 needs weights).
# s2: 4 GPUs. WS2 matrix (rows 34-36) on one node, TP/EP 1/2/4, layers 0 and 1, strict vs golden.
#
# VS3_WEIGHTS set: s0 / s1 also run the real-weight arms (rows 03, 06/07, 14, 18-20, 27, 28 and the
# pytest cases that read the checkpoint). Unset: those arms are skipped and the verdict is
# compared with the no-weights B200 reference. VS3_WEIGHTS must be outside the checkout and OUT.
# GPUS= picks GPUs by nvidia-smi index (default 0 for s0/s1, 0,1,2,3 for s2); only those must be idle.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPUs busy/missing.
set -u
STAGE=${1:?w0, s0, s1, s2 or a1}
: "${RLK:?}" "${OUT:?}" "${TAG:?}"
THIS=$RLK/h100-handoff/vs3-new-rows-20261212
export RLK
case $STAGE in w0) NGPU=0 ;; s0|s1|a1) NGPU=1 ;; s2) NGPU=4 ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
W=${VS3_WEIGHTS:-}
[ "$STAGE" = w0 ] && [ -z "$W" ] && { echo "w0 needs VS3_WEIGHTS"; exit 2; }
if [ -n "$W" ]; then
  case $(realpath -m "$W")/ in "$(realpath "$RLK")"/*|"$(realpath -m "$OUT")"/*)
    echo "VS3_WEIGHTS must be outside the checkout and outside OUT"; exit 2 ;; esac
fi
MODE=no_weights; [ -n "$W" ] && MODE=weights
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
# private values, used only by collect.py to refuse residue; never collected
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; [ -n "$W" ] && echo "$W"; } > "$RUN/.private"
echo "$MODE" > "$RUN/mode.txt"
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
git -c safe.directory="$RLK" rev-parse HEAD > "$RUN/head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

if [ "$NGPU" != 0 ]; then
  case $STAGE in s0|s1|a1) GPUS=${GPUS:-0} ;; *) GPUS=${GPUS:-0,1,2,3} ;; esac
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
  HAVE=$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  [ "$HAVE" = "$NGPU" ] && [ "$(tr ',' '\n' <<< "$GPUS" | sort -u | wc -l)" = "$NGPU" ] || {
    echo "GPUS=$GPUS: need $NGPU distinct existing GPU indices, found $HAVE"; exit 96; }
  BUSY=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  [ "$BUSY" = 0 ] || { echo "GPUS=$GPUS busy ($BUSY compute processes)"; exit 96; }
  echo "GPUS=$GPUS idle"
  # compile caches and temp files on node-local storage, unique to this run
  CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
  trap 'rm -rf "$CACHE"' EXIT
  mkdir -p "$CACHE/tmp"
  export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
  export PYTHONPATH=$RLK PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
fi

env_report() {
  python - <<'PY'
import os, torch, triton
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(), "cc", ".".join(map(str, torch.cuda.get_device_capability())))
print("count", torch.cuda.device_count())
rlk = os.path.realpath(os.environ["RLK"]) + os.sep
print("ext", _EXT_AVAILABLE, "in_tree", bool(_EXT_AVAILABLE) and os.path.realpath(_C.__file__).startswith(rlk))
try:
    from rl_engine.models.vidu_s3.joint_attention import fa4_core
    fa4_core()
    print("fa4", True)
except Exception as exc:  # reported: the strict attention arms need it
    print("fa4", False, type(exc).__name__, str(exc)[:200])
PY
}

verify_weights() {
  python "$THIS/scripts/fetch.py" --verify-only "$W" > "$RUN/verify.log" 2>&1
  echo "verify rc=$?" | tee -a "$RUN/rc.txt"
}

gate() {  # gate <name> <script> [args...]
  local name=$1 script=$2; shift 2
  local t0=$(date +%s)
  python "benchmarks/vidu_s3/$script.py" "$@" > "$RUN/$name.log" 2>&1
  echo "$name rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
}

case $STAGE in
w0)
  python "$THIS/scripts/fetch.py" "$W" > "$RUN/fetch.log" 2>&1
  echo "fetch rc=$?" | tee "$RUN/rc.txt"
  ;;
s0)
  [ -n "$W" ] && verify_weights
  MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$RUN/build.log" 2>&1
  echo "build rc=$?" | tee -a "$RUN/rc.txt"
  env_report | tee "$RUN/env.txt"
  if [ -n "$W" ]; then export VIDU_S3_CHECKPOINT=$W; fi
  python -m pytest -p no:cacheprovider -q -rfEs tests/models/vidu_s3 tests/ops/moe/test_route_plan.py \
    > "$RUN/pytest.log" 2>&1
  echo "pytest rc=$?" | tee -a "$RUN/rc.txt"
  ;;
s1)
  [ -n "$W" ] && verify_weights
  env_report > "$RUN/env.txt"
  CKPT=(); WTS=()
  if [ -n "$W" ]; then CKPT=(--checkpoint "$W"); WTS=(--weights "$W"); fi
  if [ -n "$W" ]; then
    gate row03 row03_fingerprint_gate --out "$RUN/row03.json" "${CKPT[@]}"
    mkdir -p "$CACHE/pins"
    gate row06_07 row06_07_fixture_evidence_gate --out "$RUN/row06_07.json" "${CKPT[@]}" \
      --pins "$CACHE/pins" --fixtures avatar-mini-2L,avatar-mini-4L
  fi
  gate row10 rope_phase_tables_gate --out "$RUN/row10.json"
  gate row09 qk_rmsnorm_rope_identity_gate --out "$RUN/row09.json"
  gate row15 row15_adaln_gate --out "$RUN/row15.json"
  gate row16 row16_sandwich_norm_gate --out "$RUN/row16.json"
  gate row17 row17_dense_mlp_gate --out "$RUN/row17.json"
  gate row26 row26_flow_step_gate --out "$RUN/row26.json"
  gate row18 row18_gate --out "$RUN/row18.json" "${CKPT[@]}"
  gate row19 row19_gate --out "$RUN/row19.json" "${CKPT[@]}"
  gate row20 row20_gate --out "$RUN/row20.json" "${CKPT[@]}"
  gate row11_12 joint_attention_gate --out "$RUN/row11_12.json"
  gate row13 block_causal_kv_cache_gate --out "$RUN/row13.json"
  gate row14 streaming_replay_gate --out "$RUN/row14.json" "${WTS[@]}"
  gate row27 reference_conditioning_gate --out "$RUN/row27.json" "${WTS[@]}"
  gate row28 editing_attention_gate --out "$RUN/row28.json" "${WTS[@]}"
  gate row39 cuda_graph_gate --out "$RUN/row39.json"
  ;;
a1)
  [ -n "$W" ] && verify_weights
  env_report > "$RUN/env.txt"
  CKPT=(); [ -n "$W" ] && CKPT=(--checkpoint "$W")
  for p in a b; do
    gate row48_$p abl_moe_routing_replay --out "$RUN/row48_$p.json" "${CKPT[@]}"
    gate row49_$p abl_kv_window --out "$RUN/row49_$p.json"
    gate row50_$p abl_chunk_and_steps --out "$RUN/row50_$p.json"
  done
  ;;
s2)
  env_report > "$RUN/env.txt"
  torchrun --standalone --nproc-per-node 4 benchmarks/distributed/vidu_s3_ws2_matrix.py \
    --out "$RUN/ws2.json" --layers 0,1 --tp 1,2,4 --ep 1,2,4 --golden > "$RUN/run.log" 2>&1
  echo "ws2 rc=$?" | tee "$RUN/rc.txt"
  ;;
esac

date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
