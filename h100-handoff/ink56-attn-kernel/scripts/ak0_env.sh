#!/bin/bash
# AK0: versions, GPU, code identity. No GPU kernel runs.
source "$THIS/scripts/common.sh"
python "$THIS/scripts/env_probe.py" "$RUN/env.json" 2>&1 | tee "$RUN/env.log"
python "$THIS/scripts/check_gates.py" AK0 "$RUN"
