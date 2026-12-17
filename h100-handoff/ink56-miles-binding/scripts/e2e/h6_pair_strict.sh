#!/bin/bash
# E-pair (#879): native arm A and strict arm B, N steps each, one after the other in one job on the same 2 x 4 H100
# nodes, for a same-node step-time / throughput comparison. Arm A = the native lib_train.sh run_miles N with
# --dump-details (as h6_short_strict.sh, without the strict environment); arm B = h6_short_strict.sh's run. Native
# runs first, so no RL_KERNEL_INKLING2_* variable exists while it runs; strict_stage.sh is sourced only after it.
# Same launch layer as E3 (native run_stage.sbatch / node_entry.sh / lib_train.sh / <WORK>/h100.env); the h6_
# prefix keeps node_entry.sh's per-stage helpers (no export, so the live-checksum sidecar records nothing).
# Layout: arm A in $RUN/native/ (run/train.log, run/dump, native_launch_env.txt, native_rc.txt); arm B where E3 puts
# it ($RUN/run, $RUN/readback, strict_launch_env.txt, h6_rc.txt), so e3_gates.py and e3_collect_steps.sh apply as they
# are. The per-node samplers (gpu_mem_node*.csv, sglang_metrics_node*.jsonl) cover the whole job; the collector
# windows them per step. After both arms: e3_gates.py with E3_STEPS=N, then e3_collect_pair.sh N.
# Exit code: arm A's if it failed, else arm B's. Refusals before anything runs: 2 (bad N), 94 (no ARITH), 95 (TAG used).
# usage (stage of the native run_stage.sbatch): h6_pair_strict.sh <N>
N=${1:-}
case $N in '' | *[!0-9]* | 0*) echo "usage: h6_pair_strict.sh <steps, a positive integer>"; exit 2 ;; esac
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# strict_stage.sh makes the same two checks, but only before arm B: make them before arm A too
if [ -z "${ARITH:-}" ]; then
  echo "refused: ARITH is not set; pass ARITH=v3 on the launch line" | tee "$RUN/refused.txt"; exit 94
fi
for p in "$RUN/native" "$RUN/run" "$RUN/readback" "$RUN/strict_launch_env.txt"; do
  if [ -e "$p" ]; then echo "refused: $p exists, TAG=$TAG was used before; pick a new TAG" | tee "$RUN/refused.txt"; exit 95; fi
done
A=$RUN/native
mkdir -p "$A"
_g() { git -c safe.directory='*' -C "$@"; }
{
  echo "rl_kernel_env [$(env | grep -E '^RL_KERNEL_INKLING2_' | sort | tr '\n' ' ')]"
  echo "PYTHONPATH=${PYTHONPATH:-}"
  echo "TAG=$TAG"
  echo "native $(_g "$THIS" rev-parse HEAD 2>&1)"
  echo "native_status [$(_g "$THIS" status --porcelain -uno 2>&1 | tr '\n' ' ')]"
  echo "miles $(_g /root/miles rev-parse HEAD 2>&1)"
  echo "start_utc $(date -u +%FT%TZ)"
  echo "slurm_job_id ${SLURM_JOB_ID:-}"
} > "$A/native_launch_env.txt"
set -x
source "$THIS/scripts/lib_train.sh"
run_miles "$N" "--dump-details $A/run/dump" native/run; rcA=$?
{ set +x; } 2>/dev/null
echo "native rc=$rcA" | tee "$A/native_rc.txt"
echo "native end_utc $(date -u +%FT%TZ)" >> "$A/native_launch_env.txt"
source "$E2E/strict_stage.sh"
set -x
run_miles "$N" "--dump-details $RUN/run/dump" run; rc=$?
du -sh "$A/run/dump" "$RUN/run/dump"
{ set +x; } 2>/dev/null
echo "h6 rc=$rc" | tee "$RUN/h6_rc.txt"
E3_STEPS=$N python3 "$E2E/e3_gates.py" "$RUN" | tee "$RUN/e3_gates.txt"
bash "$E2E/e3_collect_pair.sh" "$N" > "$RUN/e3_collect.log" 2>&1; echo "collect rc=$?" | tee -a "$RUN/e3_collect.log"
[ "$rcA" != 0 ] && exit "$rcA"
exit $rc
