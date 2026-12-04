#!/bin/bash
# AK3: cross-process determinism. digest.py runs three times in fresh processes; the third one with an
# empty Triton cache (recompiles). All three digest files must be byte-identical.
source "$THIS/scripts/common.sh"
python "$THIS/scripts/digest.py" "$RUN/digest_1.json" 2>&1 | tee "$RUN/digest_1.log"
python "$THIS/scripts/digest.py" "$RUN/digest_2.json" 2>&1 | tee "$RUN/digest_2.log"
TRITON_CACHE_DIR="$RUN/triton-cache-2" python "$THIS/scripts/digest.py" "$RUN/digest_3.json" 2>&1 \
  | tee "$RUN/digest_3.log"
python "$THIS/scripts/check_gates.py" AK3 "$RUN"
