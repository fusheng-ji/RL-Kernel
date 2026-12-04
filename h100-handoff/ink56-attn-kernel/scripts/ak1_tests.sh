#!/bin/bash
# AK1: the kernel's own test file (accuracy, three-mode bitwise identity, batch/packing invariance,
# deterministic backward). Triton compiles everything fresh for this GPU (TRITON_CACHE_DIR is per run).
source "$THIS/scripts/common.sh"
python -m pytest -q -rA -p no:cacheprovider tests/models/inkling2/test_strict_attention.py \
  --junitxml="$RUN/junit.xml" 2>&1 | tee "$RUN/pytest.log"
python "$THIS/scripts/check_gates.py" AK1 "$RUN"
