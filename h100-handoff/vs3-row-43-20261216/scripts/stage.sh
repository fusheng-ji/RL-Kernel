#!/bin/bash
# RFC #1015 (Vidu S3) row 43, H100 handoff: the reward-input boundary on the released decoders. The gate decodes
# fixed-seed synthetic latents with the released streaming LightVAE video decoder and the DAC audio decoder and checks
# that what a reward model would receive (frames, PCM, manifest) is bitwise reproducible: two fresh decoder instances in
# one process, and two processes. ONE GPU. No backbone weights, no gated model, no token.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> NATIVE_DIR=<DIR> [GPUS=0] bash <RLK>/h100-handoff/vs3-row-43-20261216/scripts/stage.sh w43|e43|g43
#
# <DIR> (NATIVE_DIR): <DIR>/model-root (VAE files only for this package; a row 40 model root works too),
# <DIR>/upstream (released code at the pin) and <DIR>/env (CPython 3.14 / torch 2.11 env). If a row 40 round left
# <DIR> in place, w43 only verifies the three VAE files and e43 is not needed.
#
# w43: no GPU. fetch + verify the three VAE files (3.6 GB, public repos, no token).
# e43: no GPU. clone the released code at the pin and build the env (the same as stage e0 of the row 40 package).
# g43: 1 GPU. the row 43 gate, process 1, then process 2 compared with the manifest of process 1.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt for g43), 2 usage or environment missing, 4 run dir exists,
#             5 upstream pin or VAE files mismatch, 7 commit not available, 96 GPU busy or missing.
set -u
STAGE=${1:?w43, e43 or g43}
: "${RLK:?}" "${OUT:?}" "${TAG:?}" "${NATIVE_DIR:?}"
THIS=$RLK/h100-handoff/vs3-row-43-20261216
export RLK
UP=$NATIVE_DIR/upstream; ENVD=$NATIVE_DIR/env; MR=$NATIVE_DIR/model-root
PY=$ENVD/bin/python
PIN=8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85   # released engine, shengshu-ai/Vidu-S3
SHA=3e5505f040fc407c70fa94bb9620ede16a2190da   # row 43 commit (feat(vidu_s3): reward-input boundary ...), carried by this branch
case $STAGE in w43|e43|g43) ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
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
cd "$RLK"
G="git -c safe.directory=$RLK"
$G status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
$G rev-parse HEAD > "$RUN/scripts_head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

case $STAGE in
w43)
  mkdir -p "$MR"
  python3 "$THIS/scripts/fetch.py" --set vae "$MR" > "$RUN/fetch.log" 2>&1
  echo "fetch rc=$?" | tee "$RUN/rc.txt"
  tail -n 3 "$RUN/fetch.log"
  ;;
e43)
  command -v uv >/dev/null || python3 -m pip install --user uv > "$RUN/uv_install.log" 2>&1
  UV=$(command -v uv || echo "$HOME/.local/bin/uv")
  if [ ! -d "$UP/.git" ]; then git clone https://github.com/shengshu-ai/Vidu-S3 "$UP" > "$RUN/clone.log" 2>&1; fi
  git -C "$UP" checkout --detach "$PIN" >> "$RUN/clone.log" 2>&1
  echo "upstream $(git -C "$UP" rev-parse HEAD)" | tee "$RUN/rc.txt"
  [ "$(git -C "$UP" rev-parse HEAD)" = "$PIN" ] || { echo "upstream pin mismatch"; exit 5; }
  "$UV" venv --python 3.14 "$ENVD" > "$RUN/env.log" 2>&1
  (cd "$UP" && "$UV" pip install --python "$PY" -r requirements.txt >> "$RUN/env.log" 2>&1)
  echo "env rc=$?" | tee -a "$RUN/rc.txt"
  "$PY" - <<'PYEOF' | tee "$RUN/env.txt"
import importlib.metadata as md, sys, torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
for n in ("sageattention", "flash-attn", "transformers", "triton"):
    print(n, md.version(n))
PYEOF
  ;;
g43)
  [ -x "$PY" ] || { echo "no env at $ENVD: run stage e43 first"; exit 2; }
  [ "$(git -C "$UP" rev-parse HEAD 2>/dev/null)" = "$PIN" ] || { echo "upstream at $UP is not at $PIN: run stage e43"; exit 5; }
  python3 "$THIS/scripts/fetch.py" --verify-only --set vae "$MR" > "$RUN/verify.log" 2>&1 \
    || { echo "VAE files missing or wrong: run stage w43 (see verify.log)"; tail -n 3 "$RUN/verify.log"; exit 5; }
  $G cat-file -e "$SHA^{commit}" 2>/dev/null \
    || { echo "commit $SHA not available: it is carried by this branch; check out the whole branch"; exit 7; }
  echo "$SHA" > "$RUN/pr_head.txt"
  GPUS=${GPUS:-0}
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
  [ "$(tr ',' '\n' <<< "$GPUS" | wc -l)" = 1 ] && [ "$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)" = 1 ] \
    || { echo "GPUS=$GPUS: need exactly one existing GPU index"; exit 96; }
  BUSY=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
  [ "$BUSY" = 0 ] || { echo "GPUS=$GPUS busy ($BUSY compute processes)"; exit 96; }
  echo "GPUS=$GPUS idle"
  CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3g-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
  trap 'rm -rf "$CACHE"' EXIT
  SRC=$CACHE/src; mkdir -p "$SRC" "$CACHE/tmp" "$RUN/private"
  $G archive "$SHA" | tar -x -C "$SRC"
  echo "$CACHE" > "$RUN/.paths"; echo "$SRC" >> "$RUN/.paths"
  export TMPDIR=$CACHE/tmp TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
  export PYTHONPATH=$SRC PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
  GATE=$SRC/benchmarks/vidu_s3/row43_reward_input_gate.py
  t0=$(date +%s)
  # reports and manifests hold hashes of decoded frames and audio (weight-derived): they stay under private/
  "$PY" "$GATE" --upstream "$UP" --model-root "$MR" --out "$RUN/private/p1.json" --manifest-out "$RUN/private/m1.json" > "$RUN/gate1.log" 2>&1
  echo "gate1 rc=$?" | tee -a "$RUN/rc.txt"
  "$PY" "$GATE" --upstream "$UP" --model-root "$MR" --out "$RUN/private/p2.json" --manifest-out "$RUN/private/m2.json" \
    --against "$RUN/private/m1.json" > "$RUN/gate2.log" 2>&1
  echo "gate2 rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort | uniq -c > "$RUN/gpus.txt"
  ;;
esac
date -u +%FT%TZ > "$RUN/end.txt"
cd "$RLK"
$G status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
if [ "$STAGE" = g43 ]; then
  "$PY" "$THIS/scripts/check.py" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
fi
echo "stage $STAGE done: $RUN"
