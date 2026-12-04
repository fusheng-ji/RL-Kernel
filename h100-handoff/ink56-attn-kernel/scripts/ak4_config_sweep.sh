#!/bin/bash
# AK4: launch-config candidates for this architecture (performance only, no gate).
source "$THIS/scripts/common.sh"
python "$THIS/scripts/config_sweep.py" "$RUN/config_sweep.json" 2>&1 | tee "$RUN/config_sweep.log"
python "$THIS/scripts/check_gates.py" AK4 "$RUN"
