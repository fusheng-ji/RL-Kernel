#!/bin/bash
# Profile native and strict Inkling-2-Mini SGLang decode with nsys: one H100, inside the Miles image.
#   W      detached worktree of this branch
#   WORK   holds models/Inkling-2-Mini-bf16 and runs/
#   THIS   this folder
#   TAG    run tag; a rerun always gets a new TAG
#   NSYS   nsys binary (default: nsys on PATH)
#   CAPTURE    window (default) | full
#   MODES      default "native strict"
#   CONCURRENCY (24)  MAX_NEW_TOKENS (2048)  WARM_S (5)  UNTRACED_S (15)  WINDOW_S (8)  MEM (0.80)
#   CUDA_VISIBLE_DEVICES  one physical GPU index when several GPUs are in the step
# exit: 0 ok, 2 usage, 93 server/workload, 94 unusable trace, 95 nsys failed, 96 GPU busy, 97 no nsys
set -u
: "${W:?}" "${WORK:?}" "${THIS:?}" "${TAG:?}"
MEM=${MEM:-0.80}
NSYS=${NSYS:-nsys}
CAPTURE=${CAPTURE:-window}
MODES=${MODES:-native strict}
OUT=$WORK/runs/ink56-sglang-decode-profile-$TAG
CKPT=$WORK/models/Inkling-2-Mini-bf16
if ! "$NSYS" --version > /dev/null 2>&1; then
  echo "ERROR no working nsys ('$NSYS') in this image. Nothing is installed by this script."
  echo "Fallback: mount an Nsight Systems install that the node already has (NSYS_DIR=<its version"
  echo "directory> for run_profile.sbatch, which sets NSYS to target-linux-x64/nsys in it). See README."
  exit 97
fi
if [ -e "$OUT" ]; then echo "refusing to overwrite $OUT: use a new TAG"; exit 2; fi
mkdir -p "$OUT"
# short, node-local: nsys sessions and SGLang IPC sockets live under TMPDIR
TMPDIR=$(mktemp -d /tmp/inkp-XXXXXX) || exit 2
export TMPDIR PYTHONPATH=$W TRITON_CACHE_DIR=$OUT/triton-cache CUDA_DEVICE_ORDER=PCI_BUS_ID
cd /root || exit 2
exec > >(tee "$OUT/stage.log") 2>&1
date -u
echo "tag=$TAG tree=$(git -C "$W" rev-parse HEAD) capture=$CAPTURE mem=$MEM modes=$MODES"
git -C "$W" status --porcelain --untracked-files=no | head
SEL=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  case $CUDA_VISIBLE_DEVICES in *,*) echo "pin one GPU"; exit 2;; esac
  SEL=(-i "$CUDA_VISIBLE_DEVICES")
fi
nvidia-smi "${SEL[@]}" --query-gpu=index,name,driver_version,memory.total,memory.used,compute_cap --format=csv | tee "$OUT/gpu.txt"
count=$(python3 -c "import torch; print(torch.cuda.device_count())")
if [ "$count" != 1 ]; then echo "torch sees $count GPUs: pin one with CUDA_VISIBLE_DEVICES=<index>"; exit 2; fi
busy=$(nvidia-smi "${SEL[@]}" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024')
if [ -n "$busy" ]; then echo "gpu busy ($busy MiB): not a result, rerun on an idle GPU with a new TAG"; exit 96; fi
{
  python3 -c "import sys,torch,triton;print(sys.version.split()[0],torch.__version__,torch.version.cuda,triton.__version__,torch.cuda.get_device_name())"
  echo "sglang $(git -C /sgl-workspace/sglang rev-parse HEAD)"
} > "$OUT/env.txt" 2>&1
{ "$NSYS" --version; "$NSYS" status -e; } > "$OUT/nsys-env.txt" 2>&1
cat "$OUT/env.txt" "$OUT/nsys-env.txt"
SAMPLING=1
if grep -Eq "CPU Profiling Environment \(process-tree\): *Fail" "$OUT/nsys-env.txt"; then
  SAMPLING=0
  echo "WARNING CPU sampling unavailable on this node (see nsys-env.txt): profiling without it"
fi
run_mode() { # <mode>: drive, then summarise; returns the failing step's exit code
  local mode=$1 r
  echo "=== $mode capture=$CAPTURE $(date -u)"
  python3 "$THIS/scripts/drive.py" --mode "$mode" --repo "$W" --model "$CKPT" \
    --prompts "$W/h100-handoff/ink56-sglang-binding/reference/prompts.json" --out "$OUT/$mode" \
    --nsys "$NSYS" --capture "$CAPTURE" --sampling "$SAMPLING" --mem "$MEM" \
    --port $((31000 + 211 * ${CUDA_VISIBLE_DEVICES:-0})) \
    --concurrency "${CONCURRENCY:-24}" --max-new-tokens "${MAX_NEW_TOKENS:-2048}" \
    --warm-s "${WARM_S:-5}" --untraced-s "${UNTRACED_S:-15}" --window-s "${WINDOW_S:-8}"
  r=$?
  echo "$mode drive rc=$r"
  if [ $r != 0 ]; then return $r; fi
  python3 "$THIS/scripts/summarize.py" summary "$OUT/$mode/trace.sqlite" "$OUT/$mode/meta.json" "$OUT/$mode"
  r=$?
  echo "$mode summarize rc=$r"
  return $r
}
rc=0
for mode in $MODES; do
  run_mode "$mode"
  r=$?
  if [ $r = 94 ] && [ "$CAPTURE" = window ]; then
    echo "WARNING window capture of $mode gave no usable steps: retrying this and later modes with CAPTURE=full"
    mv "$OUT/$mode" "$OUT/$mode-window-failed"
    CAPTURE=full
    run_mode "$mode"
    r=$?
  fi
  if [ $r != 0 ]; then rc=$r; fi
done
if [ -e "$OUT/native/summary.json" ] && [ -e "$OUT/strict/summary.json" ]; then
  python3 "$THIS/scripts/summarize.py" compare "$OUT/native/summary.json" "$OUT/strict/summary.json" | tee "$OUT/compare.txt"
fi
du -sh "$OUT"/*/trace.* 2>/dev/null
rm -rf "$TMPDIR"
date -u
echo "profile rc=$rc"
exit $rc
