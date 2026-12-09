#!/bin/bash
# E3 (#879 arm B): the native Miles H100 stage h6_run100.sh (handoff/h100-miles-inkling2-20261126; 100 steps,
# --dump-details, exports after rollouts 32/65/98 and the final 99), run with the native run_stage.sbatch /
# node_entry.sh / lib_train.sh / <WORK>/h100.env, plus only the RL_KERNEL_INKLING2_* environment (strict_stage.sh).
# The file name keeps the native h6_ prefix so node_entry.sh starts the same per-stage helpers (live-engine checksum
# sidecar). $THIS is the native handoff folder; <RLK> must sit inside <WORK> (mounted) and is found from this path.
# After the run (any rc): e3_gates.py, then e3_collect.sh (gate reports for this run and, if its dump is still
# there, for arm A's H6 run). Exit code = the run's.
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$E2E/strict_stage.sh"
bash "$THIS/scripts/h6_run100.sh" "$@"; rc=$?
echo "h6 rc=$rc" | tee "$RUN/h6_rc.txt"
python3 "$E2E/e3_gates.py" "$RUN" | tee "$RUN/e3_gates.txt"
bash "$E2E/e3_collect.sh" > "$RUN/e3_collect.log" 2>&1; echo "collect rc=$?" | tee -a "$RUN/e3_collect.log"
exit $rc
