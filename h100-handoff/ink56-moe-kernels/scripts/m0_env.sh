#!/bin/bash
# M0 (1 GPU): environment, code ids, optional in-place _C build, SM90 compile probe.
STAGE=M0
source "$(dirname "$0")/common.sh"
{
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
  "$PY" -c "import sys, torch, triton; print('python', sys.version.split()[0]); print('torch', torch.__version__, torch.version.cuda); print('triton', triton.__version__); print('device', torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
  "$PY" -m pip list 2>/dev/null | grep -iE '^(torch|triton|numpy|pytest) '
  git log -1 --format='HEAD %H %s'
} > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"
check_code | tee "$OUT/code_check.txt"
grep -q CODE_OK "$OUT/code_check.txt" || { echo "STOP: code does not match"; finish stopped; exit 93; }
EXPECT_TORCH="${EXPECT_TORCH:-2.14.1+cu130}" EXPECT_TRITON="${EXPECT_TRITON:-3.8.0}" \
"$PY" - <<'PY' | tee "$OUT/version_check.txt"
import os, torch, triton
want_torch, want_triton = os.environ["EXPECT_TORCH"], os.environ["EXPECT_TRITON"]
ok = torch.__version__ == want_torch and triton.__version__ == want_triton
print("VERSIONS_AS_IMAGE" if ok else f"VERSION_MISMATCH torch {torch.__version__} triton {triton.__version__} (image: {want_torch} / {want_triton})")
PY
grep -q VERSIONS_AS_IMAGE "$OUT/version_check.txt" || { echo "STOP: report the versions, run nothing else"; finish stopped; exit 94; }
if [ "${BUILD_C:-0}" = 1 ]; then
  # In place, on this H100 node: setup.py builds for the visible GPU's arch.
  ( time "$PY" setup.py build_ext --inplace ) > "$OUT/build_c.log" 2>&1; echo "build_c rc=$?" | tee -a "$OUT/build_c.log"
fi
"$PY" -c "import rl_engine.backends.extension as e; print('C', e._C.__file__ if e._C is not None else None, hasattr(e._C, 'inkling2_grouped_gemm_forward'))" | tee "$OUT/c_extension.txt"
"$PY" "$THIS_DIR/scripts/compile_probe.py" > "$OUT/compile_probe.jsonl" 2> "$OUT/compile_probe.stderr"
echo "compile_probe rc=$?"; tail -1 "$OUT/compile_probe.jsonl"
finish
