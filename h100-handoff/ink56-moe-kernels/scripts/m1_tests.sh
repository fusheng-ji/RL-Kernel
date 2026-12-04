#!/bin/bash
# M1 (1 GPU): the kernel tests plus the INK-24/27/28 modules they build on.
STAGE=M1
source "$(dirname "$0")/common.sh"
check_code > "$OUT/code_check.txt"; grep -q CODE_OK "$OUT/code_check.txt" || { cat "$OUT/code_check.txt"; finish stopped; exit 93; }
"$PY" -m pytest -v -p no:cacheprovider -rfsx \
  tests/models/inkling2/test_moe_triton.py tests/models/inkling2/test_router.py \
  tests/models/inkling2/test_expert_merge.py tests/models/inkling2/test_dense_linear.py > "$OUT/tests.txt" 2>&1
echo "pytest rc=$?"; tail -3 "$OUT/tests.txt"
finish
