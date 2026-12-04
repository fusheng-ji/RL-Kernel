#!/bin/bash
# INK-56 strict model on one H100: run one stage. Placeholders come from the environment:
#   W     detached worktree of the tested tree (this README's commit's parent)
#   WORK  directory holding models/Inkling-2-Mini-bf16 and the outputs (runs/)
#   THIS  this folder (h100-handoff/ink56-strict-model inside W)
#   PY    the Python of the existing environment (no installs)
#   TAG   run tag; a rerun always gets a new TAG
# Usage: run_stage.sh P0|P1|P2|P3
set -u
STAGE=$1
: "${W:?}" "${WORK:?}" "${THIS:?}" "${PY:?}" "${TAG:?}"
OUT=$WORK/runs/$STAGE-$TAG
if [ -e "$OUT" ]; then echo "refusing to overwrite $OUT: use a new TAG"; exit 2; fi
mkdir -p "$OUT"
export PYTHONPATH=$W OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TRITON_CACHE_DIR=$OUT/triton-cache TMPDIR=$OUT/tmp
mkdir -p "$TMPDIR"
CKPT=$WORK/models/Inkling-2-Mini-bf16
cd "$W"
exec > >(tee "$OUT/stage.log") 2>&1
date -u
echo "stage=$STAGE tag=$TAG tree=$(git -C "$W" rev-parse HEAD)"
git -C "$W" status --porcelain --untracked-files=no | head
case $STAGE in
P0)
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap --format=csv > "$OUT/gpu.txt"
  "$PY" -c "import sys,torch,triton,safetensors;print(sys.version.split()[0],torch.__version__,torch.version.cuda,triton.__version__,safetensors.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability())" > "$OUT/env.txt"
  cat "$OUT/gpu.txt" "$OUT/env.txt"
  (cd "$CKPT" && find . -type f -not -path './.cache/*' -print0 | sort -z | xargs -0 sha256sum) > "$OUT/checkpoint-bf16.sha256"
  # Order-insensitive (sort order depends on the locale).
  if diff <(LC_ALL=C sort -k2 "$OUT/checkpoint-bf16.sha256") "$THIS/reference/checkpoint-bf16.sha256" > "$OUT/checkpoint.diff"; then
    echo CHECKPOINT_IDENTICAL; else echo CHECKPOINT_DIFFERS; head "$OUT/checkpoint.diff"; fi
  "$PY" -c "import rl_engine.models.inkling2.strict as s; c=s.StrictInkling2Config.from_hf('$CKPT'); print('config_matches_default', c == s.StrictInkling2Config(), 'visits', c.num_visits)"
  ;;
P1)
  timeout 3600 "$PY" -m pytest -q -p no:cacheprovider tests/models/inkling2/test_strict_model.py --durations=6 > "$OUT/pytest.log" 2>&1
  echo "pytest rc=$?"; tail -12 "$OUT/pytest.log"
  ;;
P2)
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv > "$OUT/gpu_before.txt"; cat "$OUT/gpu_before.txt"
  timeout 14400 "$PY" "$THIS/scripts/p2_check.py" "$W" "$CKPT" "$THIS/reference/b200-native-samples.json" "$OUT" > "$OUT/run.log" 2>&1
  echo "p2 rc=$?"; tail -3 "$OUT/run.log"
  "$PY" "$THIS/scripts/p2_gate.py" "$OUT/report.json" | tee "$OUT/gate.txt"
  ;;
P3)
  P2OUT=${P2OUT:?set P2OUT to the green P2 run directory}
  "$PY" "$THIS/scripts/p3_compare_b200.py" "$THIS/reference/b200-export.json" "$P2OUT/export.json" "$OUT/h100_vs_b200.json"
  ;;
*) echo "unknown stage $STAGE"; exit 2;;
esac
date -u
