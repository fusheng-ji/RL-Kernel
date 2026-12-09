# Sourced by the strict end-to-end wrappers (h3_ / h5_ / h6_strict.sh) at the start of the stage, on node 0, after
# node_entry.sh has started Ray. Sets the RL-Kernel strict switch for this stage's Miles job only (the Ray daemons
# do not carry it; the RL-Kernel bootstrap copies it into the job's runtime_env) and records the provenance.
# Refuses (exit 94) without an explicit ARITH, and (exit 95) when this TAG's run directory was used before.
RLK=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
if [ -z "${ARITH:-}" ]; then
  echo "refused: ARITH is not set; pass ARITH=v3 on the launch line" | tee "$RUN/refused.txt"; exit 94
fi
for p in "$RUN/run" "$RUN/readback" "$RUN/strict_launch_env.txt"; do
  if [ -e "$p" ]; then echo "refused: $p exists, TAG=$TAG was used before; pick a new TAG" | tee "$RUN/refused.txt"; exit 95; fi
done
export ARITH
echo "ARITH=$ARITH" > "$RUN/arith.txt"
READBACK=$RUN/readback
mkdir -p "$READBACK"
source "$RLK/h100-handoff/ink56-miles-binding/scripts/strict_env.sh" strict
_g() { git -c safe.directory='*' -C "$@"; }
{
  env | grep -E "^RL_KERNEL_INKLING2_" | sort
  echo "PYTHONPATH=$PYTHONPATH"
  echo "TAG=$TAG"
  echo "rlk $(_g "$RLK" rev-parse HEAD 2>&1)"
  echo "rlk_status [$(_g "$RLK" status --porcelain -uno 2>&1 | tr '\n' ' ')]"
  echo "rlk_rl_engine_tree $(_g "$RLK" rev-parse HEAD:rl_engine 2>&1)"
  echo "rlk_tests_tree $(_g "$RLK" rev-parse HEAD:tests 2>&1)"
  echo "native $(_g "$THIS" rev-parse HEAD 2>&1)"
  echo "native_status [$(_g "$THIS" status --porcelain -uno 2>&1 | tr '\n' ' ')]"
  echo "miles $(_g /root/miles rev-parse HEAD 2>&1)"
  echo "start_utc $(date -u +%FT%TZ)"
  echo "slurm_job_id ${SLURM_JOB_ID:-}"
} > "$RUN/strict_launch_env.txt"
