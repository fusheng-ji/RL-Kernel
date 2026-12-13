#!/bin/bash
# RFC #642 Task 25 H100 handoff: GDN backward and state gradients on one GPU.
# usage: W=<RL-Kernel tree> H=<this handoff tree> OUT=<output dir> [WEIGHTS=<ckpt dir>] [PIN=<sha>] run_task25.sh
# Stages: T0 environment + idle check, T1 tests, T2 evidence script, T3 comparison with the B200 reference.
set -u
: "${W:?}" "${H:?}" "${OUT:?}"
PIN=${PIN:-}
D=$H/h100-handoff/rfc642-task25-20261213
mkdir -p "$OUT"/{T0,T1,T2,T3}
export PYTHONPATH=$W OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
C=/tmp/rlk-t25-triton-$$; rm -rf "$C"; mkdir -p "$C"; export TRITON_CACHE_DIR=$C   # node-local, recreated per run
cd "$W" || exit 99

# ---- T0 ----
{
  echo "head $(git rev-parse HEAD)"
  python - <<'PY'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
print("device", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
PY
  pip list 2>/dev/null | grep -iE '^(torch|triton|safetensors|pytest) '
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
} > "$OUT/T0/env.txt" 2>&1
git status --porcelain --untracked-files=no > "$OUT/T0/status-before.txt"
if [ -n "$PIN" ] && [ "$(git rev-parse HEAD)" != "$PIN" ]; then echo "pin mismatch" | tee "$OUT/T0/FAIL"; exit 97; fi
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -gt 1024 ]; then echo "GPU not idle (${used} MiB used)" | tee "$OUT/T0/FAIL"; exit 96; fi

# ---- T1 ----
python -m pytest -v -p no:cacheprovider -rfEs tests/ops/linear_attn tests/reference/linear_attn \
  > "$OUT/T1/tests.txt" 2>&1; echo "T1 rc=$?" | tee "$OUT/T1/rc.txt"

# ---- T2 ----
ARGS=(--out "$OUT/T2/report.json" --long)
[ -n "${WEIGHTS:-}" ] && ARGS+=(--weights "$WEIGHTS" --layers 0 1)
python benchmarks/operators/linear_attn/gdn_backward_check.py "${ARGS[@]}" > "$OUT/T2/run.log" 2>&1
echo "T2 rc=$?" | tee "$OUT/T2/rc.txt"

# ---- T3 ----
python "$D/compare_b200.py" "$OUT/T2/report.json" "$D/reference/b200-task25.json" > "$OUT/T3/verdict.json" 2> "$OUT/T3/compare.log"
echo "T3 rc=$?" | tee "$OUT/T3/rc.txt"
git status --porcelain --untracked-files=no > "$OUT/T0/status-after.txt"
rm -rf "$C"
