#!/bin/bash
# INK-54 / INK-56 P3 SGLang strict binding, one H100, inside the Miles image. One stage per call.
#   W      detached worktree of the tested tree
#   WORK   holds models/Inkling-2-Mini-bf16 and runs/
#   THIS   this folder
#   TAG    run tag; a rerun always gets a new TAG
#   MEM    SGLang --mem-fraction-static (default 0.80; the Miles flag 0.55 does not fit 80 GB)
# Usage: stage.sh S0|S1|S2|S3
set -u
STAGE=$1
: "${W:?}" "${WORK:?}" "${THIS:?}" "${TAG:?}"
MEM=${MEM:-0.80}
OUT=$WORK/runs/ink56-sglang-$STAGE-$TAG
if [ -e "$OUT" ]; then echo "refusing to overwrite $OUT: use a new TAG"; exit 2; fi
mkdir -p "$OUT/tmp"
export PYTHONPATH=$W TRITON_CACHE_DIR=$OUT/triton-cache TMPDIR=$OUT/tmp
CKPT=$WORK/models/Inkling-2-Mini-bf16
ROLLOUT=$OUT/prompts.pt  # the probe's prompts, from reference/prompts.json (Miles dump format)
CHECK="python3 $W/scripts/inkling2_sglang_strict_check.py"
# same workload as the B200 reference; --extra must stay last (it takes the rest of the line)
PROBE="--model $CKPT --rollout $ROLLOUT --n 16 --max-new-tokens 64 --tput-requests 16 --tput-tokens 64"
cd /root
exec > >(tee "$OUT/stage.log") 2>&1
python3 -c "import json, torch; torch.save(json.load(open('$THIS/reference/prompts.json')), '$ROLLOUT')"
date -u
echo "stage=$STAGE tag=$TAG tree=$(git -C "$W" rev-parse HEAD) mem=$MEM"
git -C "$W" status --porcelain --untracked-files=no | head
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap --format=csv | tee "$OUT/gpu.txt"
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024')
if [ -n "$busy" ]; then echo "gpu busy ($busy MiB): not a result, rerun on an idle GPU with a new TAG"; exit 96; fi
case $STAGE in
S0)
  {
    python3 -c "import sys,torch,triton;print(sys.version.split()[0],torch.__version__,torch.version.cuda,triton.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability())"
    echo "sglang $(git -C /sgl-workspace/sglang rev-parse HEAD)"
    git -C /sgl-workspace/sglang diff --stat | tail -2
    echo "miles $(git -C /root/miles rev-parse HEAD)"
  } > "$OUT/env.txt" 2>&1
  git -C /sgl-workspace/sglang diff > "$OUT/sglang-local.diff"
  cat "$OUT/env.txt"
  (cd "$CKPT" && find . -type f -not -path './.cache/*' -print0 | sort -z | xargs -0 sha256sum) > "$OUT/checkpoint-bf16.sha256"
  if diff <(LC_ALL=C sort -k2 "$OUT/checkpoint-bf16.sha256") <(LC_ALL=C sort -k2 "$THIS/reference/checkpoint-bf16.sha256") > "$OUT/checkpoint.diff"; then
    echo CHECKPOINT_IDENTICAL; else echo CHECKPOINT_DIFFERS; head "$OUT/checkpoint.diff"; fi
  python3 -c "
import rl_engine.integrations.engines.rollout.sglang.inkling2_strict.model as m
import rl_engine.models.inkling2.strict as s
c = s.StrictInkling2Config.from_hf('$CKPT')
print('package', [k.__name__ for k in m.EntryClass], 'visits', c.num_visits)"
  ;;
S1)
  # native and passthrough on the same GPU, same flags
  $CHECK probe --mode native $PROBE --out "$OUT/native.pt" --log "$OUT/server_native.log" --extra --mem-fraction-static "$MEM"
  echo "native rc=$?"; sleep 15
  $CHECK probe --mode passthrough $PROBE --out "$OUT/passthrough.pt" --log "$OUT/server_passthrough.log" --extra --mem-fraction-static "$MEM"
  echo "passthrough rc=$?"
  $CHECK compare "$OUT/native.pt" "$OUT/passthrough.pt" > "$OUT/compare.json"; cat "$OUT/compare.json"
  python3 "$THIS/scripts/gate.py" S1 "$OUT" | tee "$OUT/gate.txt"
  ;;
S2)
  RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS=$CKPT RL_KERNEL_INKLING2_SGLANG_ROUTES_DIR=$OUT/routes RL_KERNEL_INKLING2_READBACK_DIR=$OUT/readback \
    $CHECK probe --mode strict $PROBE --out "$OUT/strict.pt" --log "$OUT/server_strict.log" --extra --mem-fraction-static "$MEM"
  echo "strict rc=$?"; sleep 10
  $CHECK recompute --probe "$OUT/strict.pt" --model "$CKPT" --rollout "$ROLLOUT" --out "$OUT/recompute.json" --pack-tokens 8192
  echo "recompute rc=$?"
  $CHECK compare "$OUT/strict.pt" "$OUT/strict.pt" > "$OUT/self_compare.json"
  python3 "$THIS/scripts/gate.py" S2 "$OUT" | tee "$OUT/gate.txt"
  ;;
S3)
  # every prompt split into 512-token prefill chunks: extends that continue a cached prefix
  RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS=$CKPT RL_KERNEL_INKLING2_READBACK_DIR=$OUT/readback \
    $CHECK probe --mode strict --model "$CKPT" --rollout "$ROLLOUT" --n 4 --max-new-tokens 16 --tput-requests 4 --tput-tokens 16 \
    --out "$OUT/strict.pt" --log "$OUT/server_strict.log" --extra --mem-fraction-static "$MEM" --chunked-prefill-size 512
  echo "strict rc=$?"; sleep 10
  $CHECK recompute --probe "$OUT/strict.pt" --model "$CKPT" --rollout "$ROLLOUT" --out "$OUT/recompute.json" --pack-tokens 8192
  echo "recompute rc=$?"
  python3 "$THIS/scripts/gate.py" S3 "$OUT" | tee "$OUT/gate.txt"
  ;;
*) echo "unknown stage $STAGE"; exit 2;;
esac
nvidia-smi --query-gpu=memory.used --format=csv
date -u
