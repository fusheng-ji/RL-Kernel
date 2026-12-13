#!/bin/bash
# RFC #1015 row 40 (Vidu S3 native engine baseline) H100 handoff: run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> NATIVE_DIR=<DIR> [HF_TOKEN=<token>] bash <RLK>/h100-handoff/rfc1015-40-native-20261213/scripts/stage.sh p0|w0|e0|n0|n1|n2|n3
#
# <DIR> (NATIVE_DIR) holds, outside the checkout and outside OUT:  <DIR>/model-root  (weights),
#                    <DIR>/upstream (released code at the pinned commit),  <DIR>/env  (CPython 3.14 venv).
#
# p0: no GPU. pre-flight: network, token, disk, driver, tools. Fails fast (exit codes in scripts/preflight.py).
# w0: no GPU. fetch + verify the Mini set (set mini; plus the Avatar-Pro set when WITH_PRO=avatar).
# e0: no GPU. clone shengshu-ai/Vidu-S3 at the pin, build the CPython 3.14 / torch 2.11.0+cu130 env.
# n0: 4 GPUs. released CLI --check-only (both tasks) + Avatar-Mini smoke, 4 s, x2 (recorder end to end).
# n1: 4 GPUs. Avatar-Mini official example, 30 s (61 backbone chunks), x2.
# n2: 4 GPUs. Editing-Mini official example, full source video, x2.
# n3: 4 GPUs. OPTIONAL Avatar-Pro (W4A8), 4 s, x2.   Needs WITH_PRO=avatar at w0.
# GPUS= picks GPUs by nvidia-smi index (default 0,1,2,3); only those must be idle.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPUs busy/missing.
set -u
STAGE=${1:?p0, w0, e0, n0, n1, n2 or n3}
: "${RLK:?}" "${OUT:?}" "${TAG:?}" "${NATIVE_DIR:?}"
THIS=$RLK/h100-handoff/rfc1015-40-native-20261213
export RLK
UP=$NATIVE_DIR/upstream; ENVD=$NATIVE_DIR/env; MR=$NATIVE_DIR/model-root
PY=$ENVD/bin/python
PIN=8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85
case $STAGE in p0|w0|e0) NGPU=0 ;; n0|n1|n2|n3) NGPU=4 ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
for p in "$NATIVE_DIR"; do
  case $(realpath -m "$p")/ in "$(realpath "$RLK")"/*|"$(realpath -m "$OUT")"/*)
    echo "NATIVE_DIR must be outside the checkout and outside OUT"; exit 2 ;; esac
done
RUN=$OUT/$STAGE-$TAG
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
# private values, used only by collect.py to refuse residue; never collected
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; echo "$NATIVE_DIR"; } > "$RUN/.private"
# (HF_TOKEN is never written to a file: collect.py reads it from the environment at collect time)
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
git -c safe.directory="$RLK" rev-parse HEAD > "$RUN/head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

if [ "$NGPU" != 0 ]; then
  GPUS=${GPUS:-0,1,2,3}
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
  HAVE=$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
  [ "$HAVE" = "$NGPU" ] && [ "$(tr ',' '\n' <<< "$GPUS" | sort -u | wc -l)" = "$NGPU" ] || {
    echo "GPUS=$GPUS: need $NGPU distinct existing GPU indices, found $HAVE"; exit 96; }
  BUSY=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  [ "$BUSY" = 0 ] || { echo "GPUS=$GPUS busy ($BUSY compute processes)"; exit 96; }
  echo "GPUS=$GPUS idle"
  [ -x "$PY" ] || { echo "no env at $ENVD: run e0 first"; exit 2; }
  CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3n-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
  trap 'rm -rf "$CACHE"' EXIT
  mkdir -p "$CACHE/tmp"
  export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
  export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
fi

native() {  # native <name> <repeat> <offline CLI args...>
  local name=$1 rep=$2; shift 2
  local t0=$(date +%s)
  "$PY" "$RLK/benchmarks/vidu_s3/native_baseline.py" run --upstream "$UP" --model-root "$MR" \
    --out "$RUN/native/$name" --repeat "$rep" -- "$@" > "$RUN/$name.log" 2>&1
  echo "$name rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
}

case $STAGE in
p0)
  PRO=(); [ "${WITH_PRO:-}" = avatar ] && PRO=(--pro)
  python3 "$THIS/scripts/preflight.py" "${PRO[@]}" "$NATIVE_DIR" > "$RUN/preflight.log" 2>&1
  echo "preflight rc=$?" | tee "$RUN/rc.txt"
  cat "$RUN/preflight.log"
  ;;
w0)
  SETS=(--set mini)
  case ${WITH_PRO:-} in avatar) SETS+=(--set pro-avatar) ;; "") ;; *) echo "WITH_PRO must be avatar or unset"; exit 2 ;; esac
  python3 "$THIS/scripts/fetch.py" "${SETS[@]}" "$MR" > "$RUN/fetch.log" 2>&1
  echo "fetch rc=$?" | tee "$RUN/rc.txt"
  ;;
e0)
  command -v uv >/dev/null || python3 -m pip install --user uv > "$RUN/uv_install.log" 2>&1
  UV=$(command -v uv || echo "$HOME/.local/bin/uv")
  if [ ! -d "$UP/.git" ]; then git clone https://github.com/shengshu-ai/Vidu-S3 "$UP" > "$RUN/clone.log" 2>&1; fi
  git -C "$UP" checkout --detach "$PIN" >> "$RUN/clone.log" 2>&1
  echo "upstream $(git -C "$UP" rev-parse HEAD)" | tee "$RUN/rc.txt"
  [ "$(git -C "$UP" rev-parse HEAD)" = "$PIN" ] || { echo "upstream pin mismatch"; exit 5; }
  "$UV" venv --python 3.14 "$ENVD" > "$RUN/env.log" 2>&1
  (cd "$UP" && "$UV" pip install --python "$PY" -r requirements.txt >> "$RUN/env.log" 2>&1)
  echo "env rc=$?" | tee -a "$RUN/rc.txt"
  "$PY" - <<'PY' | tee "$RUN/env.txt"
import importlib.metadata as md, sys, torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
for n in ("sageattention", "flash-attn", "transformers", "triton"):
    print(n, md.version(n))
import sageattention, flash_attn  # noqa: F401  (the wheels import; the SM90 kernels need a GPU)
print("attention wheels import ok")
PY
  ;;
n0)
  for t in avatar editing; do
    (cd "$UP" && "$PY" -m engine.apps.offline_inference $t --variant mini --model-root "$MR" --check-only) \
      > "$RUN/check_$t.log" 2>&1
    echo "check_$t rc=$?" | tee -a "$RUN/rc.txt"
  done
  native smoke 2 avatar --variant mini --duration 4
  ;;
n1) native avatar-mini-30s 2 avatar --variant mini ;;
n2) native editing-mini 2 editing --variant mini ;;
n3) native avatar-pro-4s 2 avatar --variant pro --duration 4 ;;
esac

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
date -u +%FT%TZ > "$RUN/end.txt"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
CHK=python3; [ -x "$PY" ] && CHK=$PY
"$CHK" "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
