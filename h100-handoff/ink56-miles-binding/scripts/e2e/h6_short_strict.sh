#!/bin/bash
# E3 ladder (#879 arm B at 1 and 10 steps) on 2 x 4 H100: h6_strict.sh with N steps instead of 100. The native
# h6_run100.sh fixes 100 steps, checkpoints every 33 and makes four HF exports, so this stage calls the native
# lib_train.sh run_miles itself: N steps, --dump-details, no --save / --save-hf. Everything else as E3: the native
# run_stage.sbatch / node_entry.sh / lib_train.sh / <WORK>/h100.env, plus only the RL_KERNEL_INKLING2_* environment
# (strict_stage.sh, which refuses without ARITH or on a used TAG). The h6_ prefix keeps node_entry.sh's per-stage
# helpers as for E3; the live-checksum sidecar follows HF exports only, so with none it records no entry.
# After the run (any rc): e3_gates.py with E3_STEPS=N, then e3_collect_steps.sh N. Exit code = the run's.
# usage (stage of the native run_stage.sbatch): h6_short_strict.sh <N>
N=${1:-}
case $N in '' | *[!0-9]* | 0*) echo "usage: h6_short_strict.sh <steps, a positive integer>"; exit 2 ;; esac
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$E2E/strict_stage.sh"
set -x
source "$THIS/scripts/lib_train.sh"
run_miles "$N" "--dump-details $RUN/run/dump" run; rc=$?
du -sh "$RUN/run/dump"
{ set +x; } 2>/dev/null
echo "h6 rc=$rc" | tee "$RUN/h6_rc.txt"
E3_STEPS=$N python3 "$E2E/e3_gates.py" "$RUN" | tee "$RUN/e3_gates.txt"
bash "$E2E/e3_collect_steps.sh" "$N" > "$RUN/e3_collect.log" 2>&1; echo "collect rc=$?" | tee -a "$RUN/e3_collect.log"
exit $rc
