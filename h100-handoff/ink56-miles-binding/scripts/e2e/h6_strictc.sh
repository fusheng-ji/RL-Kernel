#!/bin/bash
# C2: arm C, 100 steps. Arm A's own H6 stage h6_run100.sh (exports 32/65/98/99, checkpoints every 33, --dump-details)
# with arm A's launch layer; the file name keeps the h6_ prefix so node_entry.sh starts the live checksum sidecar.
# Adds only the strict switch and the SGLang strict package (strictc_stage.sh). After the run (any rc): e3c_gates.py,
# then e3_collect.sh (reports for this run, named h100_strict_100*, and for arm A's H6 run if its dump is there).
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$E2E/strictc_stage.sh"
bash "$THIS/scripts/h6_run100.sh" "$@"; rc=$?
echo "h6 rc=$rc" | tee "$RUN/h6_rc.txt"
python3 "$E2E/e3c_gates.py" "$RUN" | tee "$RUN/e3_gates.txt"
bash "$E2E/e3_collect.sh" > "$RUN/e3_collect.log" 2>&1; echo "collect rc=$?" | tee -a "$RUN/e3_collect.log"
exit $rc
