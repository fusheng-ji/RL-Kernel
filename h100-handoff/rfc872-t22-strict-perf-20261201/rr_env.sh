# shellcheck shell=bash
# Settings and helpers shared by the rr_*.sh scripts of the task-22 A/B. Source it; do not run it.
# Set AREAL_BUNDLE, RR_OUT and RR_BUNDLE_SCRIPTS (README step 0); the rest has defaults. Keep them fixed for the whole re-run.

: "${AREAL_BUNDLE:?set AREAL_BUNDLE to the AReaL bundle used for the 2026-11-29 joint re-run}"
: "${RR_OUT:?set RR_OUT to the output root on the shared filesystem}"
RR_TREE_AFTER=${RR_TREE_AFTER:-$RR_OUT/trees/rlk-after}    # checkout of handoff/h100-rfc872-t22-strict-perf-20261201
RR_TREE_BEFORE=${RR_TREE_BEFORE:-$RR_OUT/trees/rlk-before} # checkout of handoff/h100-areal-rerun-20261129 (round 1)
RR_TREE_FIX=${RR_TREE_FIX:-$RR_OUT/trees/rlk-fix}          # round 3: checkout of handoff/h100-rfc872-t22-review-fix-20261208
# Node-local FA4 CuTe JIT cache for both RL-Kernel arms (same path on both nodes). Not on the shared filesystem.
RR_FA4_CACHE=${RR_FA4_CACHE:-/tmp/rlk-rr-$(id -u)/fa4-cute-cache}
RR_BUNDLE_SCRIPTS=${RR_BUNDLE_SCRIPTS:?set RR_BUNDLE_SCRIPTS to the bundle directory holding start_ray.sh and cluster_env.sh}
RR_RAY_PORT=${RAY_PORT:-26379}
RR_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# The srun steps (rr_start_ray.sh, rr_verify.sh, rr_build.sh --inner) read these from the environment.
export AREAL_BUNDLE RR_OUT RR_TREE_AFTER RR_TREE_BEFORE RR_TREE_FIX RR_FA4_CACHE RR_BUNDLE_SCRIPTS RR_RAY_PORT RR_HERE

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$RR_OUT/rr.log" >&2; }

# The two nodes of the job, in scontrol order: node-a (Ray head and driver), node-b (Ray worker).
nodes_of() { scontrol show hostnames "$(squeue -h -j "$1" -o '%N')"; }

# Full CPU count per node of the job (NumCPUs / NumNodes), for `srun -c`. All Ray, driver, probe and
# snapshot steps use it. Not CPUs/Task: on an --exclusive job without --cpus-per-task that is 1.
job_cpus_per_node() {
  local info cpus nodes
  info=$(scontrol show job "$1")
  cpus=$(grep -oE 'NumCPUs=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  nodes=$(grep -oE 'NumNodes=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  [ -n "$cpus" ] && [ -n "$nodes" ] && [ "$nodes" = 2 ] && echo $(( cpus / nodes ))
}

# Steps of this re-run (all are named rr_*), so that stopping a run never touches anything else.
rr_steps() { squeue -h -s -j "$1" -o '%i|%j' | awk -F'|' '$2 ~ /^rr_/ {print $1}'; }
rr_stop() {
  local j=$1 out=$2 s
  for s in $(rr_steps "$j"); do echo "$s" >> "$out/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(rr_steps "$j")" ] && return 0; sleep 5; done
  log "rr: own steps still alive after 60 s"; return 1
}

# Recorded at the start of every step.
RR_REC='echo "host=$(hostname -s | md5sum | cut -c1-6) date=$(date -u +%FT%TZ)"; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/self/status; echo "nproc $(nproc)"'

# One snapshot of a node: load, top CPU users, and every tracked process of this account with its cpuset,
# thread count, OMP_NUM_THREADS, PYTHONPATH, any mapped rl_engine/_C*.so and working directory (together
# they show which RL-Kernel tree the process imports; rr_check.py resolves it).
# Actor ranks run as AReaL's rpc_server or, in observe/strict/profile/fused runs, as RL-Kernel's
# orchestrators.areal.worker wrapper around it; the filter matches both.
RR_SNAP='echo "== $(date -u +%FT%TZ) host=$(hostname -s | md5sum | cut -c1-6)"; uptime; echo "-- top 10 by CPU"
ps -eo pid,nlwp,psr,pcpu,comm --sort=-pcpu | head -11
for p in $(pgrep -u "$USER" -f "rpc_server|orchestrators\.areal\.worker|ray::|vllm|run_trainer|raylet|gcs_server"); do
  [ "$p" = "$$" ] && continue; grep -q "top 10 by CPU" /proc/$p/cmdline 2>/dev/null && continue
  echo "-- pid $p"; ps -o pid,nlwp,psr,pcpu,args -p "$p" | tail -n +2 | cut -c1-800
  taskset -cp "$p" 2>&1; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/$p/status 2>/dev/null
  tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -E "^(OMP_NUM_THREADS|PYTHONPATH)=" | sed "s/^/env /"
  grep -oE "/[^ ]*/rl_engine/_C[^ /]*\.so" /proc/$p/maps 2>/dev/null | sort -u | sed "s/^/maps /"
  echo "cwd $(readlink /proc/$p/cwd 2>/dev/null)"
done'

# Variables a top-level srun would inherit from the launching shell and that could shrink a step's CPU set.
rr_clean_launch_shell() {
  local v
  for v in SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE \
           $(env | grep -oE '^SLURM_CPU_BIND[A-Z_]*'); do unset "$v"; done
  unset CUDA_HOME CUDA_PATH FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED FLASH_ATTENTION_CUTE_DSL_CACHE_DIR PYTHONPATH
}
