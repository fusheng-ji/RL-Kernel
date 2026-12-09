#!/bin/bash
# RFC #1015 (Vidu S3) row 14 real-weight H100 handoff: one stage, run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> VS3_WEIGHTS=<WEIGHTS> bash <RLK>/h100-handoff/vs3-row14-weights-20261209/scripts/stage.sh w0|w1
#
# w0: no GPU needed. fetch + verify the 3 Vidu S3 files (7.9 GB) into <WEIGHTS>.
# w1: 1 GPU.  build _C for the visible GPU, env check, row 14 gate with --weights <WEIGHTS>.
#
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPU busy.
set -u
STAGE=${1:?w0 or w1}
: "${RLK:?}" "${OUT:?}" "${TAG:?}" "${VS3_WEIGHTS:?}"
THIS=$RLK/h100-handoff/vs3-row14-weights-20261209
export RLK
case $STAGE in w0|w1) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
case $(realpath -m "$VS3_WEIGHTS")/ in "$(realpath "$RLK")"/*|"$(realpath -m "$OUT")"/*)
  echo "VS3_WEIGHTS must be outside the checkout and outside OUT"; exit 2 ;; esac
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
# private values, used only by collect.py to refuse residue; never collected
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; echo "$VS3_WEIGHTS"; } > "$RUN/.private"
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
date -u +%FT%TZ > "$RUN/start.txt"

case $STAGE in
w0)
  python "$THIS/scripts/fetch.py" "$VS3_WEIGHTS" > "$RUN/fetch.log" 2>&1
  echo "fetch rc=$?" | tee "$RUN/rc.txt"
  ;;
w1)
  BUSY=$(nvidia-smi -i "${GPUS:-0}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  [ "$BUSY" = 0 ] || { echo "GPU busy ($BUSY procs)"; exit 96; }
  # compile caches on node-local storage, unique to this run
  CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
  trap 'rm -rf "$CACHE"' EXIT
  export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
  export PYTHONPATH=$RLK PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  export CUDA_VISIBLE_DEVICES=${GPUS:-0}
  # the gate only reads files fetch.py verified; refuse to run on anything else
  python "$THIS/scripts/fetch.py" --verify-only "$VS3_WEIGHTS" > "$RUN/verify.log" 2>&1
  echo "verify rc=$?" | tee "$RUN/rc.txt"
  MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$RUN/build.log" 2>&1
  echo "build rc=$?" | tee -a "$RUN/rc.txt"
  python - > "$RUN/env.txt" 2>&1 <<'PY'
import os, torch, triton
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(), "cc", ".".join(map(str, torch.cuda.get_device_capability())))
rlk = os.path.realpath(os.environ["RLK"]) + os.sep
print("ext", _EXT_AVAILABLE, "in_tree", bool(_EXT_AVAILABLE) and os.path.realpath(_C.__file__).startswith(rlk))
try:
    from rl_engine.models.vidu_s3.joint_attention import fa4_core
    fa4_core()
    print("fa4", True)
except Exception as exc:  # reported, the strict arm needs it
    print("fa4", False, type(exc).__name__, str(exc)[:200])
PY
  cat "$RUN/env.txt"
  t0=$(date +%s)
  python benchmarks/vidu_s3/streaming_replay_gate.py --out "$RUN/row14.json" --weights "$VS3_WEIGHTS" \
    > "$RUN/row14.log" 2>&1
  echo "row14 rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  ;;
esac

date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
