# shellcheck shell=bash
# Settings and helpers shared by the t17_*.sh scripts. Source it; do not run it.
# Set the four required variables (README step 0); the rest has defaults. Keep them fixed for the whole package.

: "${AREAL_BUNDLE:?set AREAL_BUNDLE to the AReaL bundle of the joint re-run (activate.sh, AReaL/)}"
: "${T17_BUNDLE_SCRIPTS:?set T17_BUNDLE_SCRIPTS to the bundle directory holding start_ray.sh and cluster_env.sh}"
: "${T17_OUT:?set T17_OUT to the output root on the shared filesystem (not the home quota)}"
: "${T17_MODEL:?set T17_MODEL to the local Qwen3-8B HF checkpoint used by the joint re-run}"
T17_TREE=${T17_TREE:-$T17_OUT/trees/rlk-t17}         # checkout of handoff/h100-rfc872-t17-baseline-20261201
T17_AREAL_ROOT=${T17_AREAL_ROOT:-$AREAL_BUNDLE/AReaL}  # AReaL checkout of the bundle
T17_DATA=${T17_DATA:-$T17_OUT/data}                   # prepare_data.py output
T17_RAY_PORT=${RAY_PORT:-26379}
T17_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T17_PKG=rl_engine.integrations.orchestrators.areal.experiments.outcome
export AREAL_BUNDLE T17_BUNDLE_SCRIPTS T17_OUT T17_MODEL T17_TREE T17_AREAL_ROOT T17_DATA T17_RAY_PORT T17_HERE T17_PKG

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$T17_OUT/t17.log" >&2; }

# The two nodes of the job, in scontrol order: node-a (Ray head, driver, Megatron actor), node-b (Ray worker, vLLM).
nodes_of() { scontrol show hostnames "$(squeue -h -j "$1" -o '%N')"; }

# Full CPU count per node (NumCPUs / NumNodes) for `srun -c`; not CPUs/Task, which is 1 on an
# --exclusive job without --cpus-per-task.
job_cpus_per_node() {
  local info cpus nodes
  info=$(scontrol show job "$1")
  cpus=$(grep -oE 'NumCPUs=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  nodes=$(grep -oE 'NumNodes=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  [ -n "$cpus" ] && [ -n "$nodes" ] && [ "$nodes" = 2 ] && echo $(( cpus / nodes ))
}

remaining_min() {  # squeue %L: [days-]hours:minutes:seconds, or minutes:seconds
  local l d=0 h=0 m=0 a b c; l=$(squeue -h -j "$1" -o '%L')
  [[ $l == *-* ]] && { d=${l%%-*}; l=${l#*-}; }
  IFS=: read -r a b c <<<"$l"; if [ -n "${c:-}" ]; then h=$a; m=$b; else m=$a; fi
  echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m ))
}

# Every step of this package is named t17_*, so stopping never touches anything else.
t17_steps() { squeue -h -s -j "$1" -o '%i|%j' | awk -F'|' '$2 ~ /^t17_/ {print $1}'; }
t17_stop() {
  local j=$1 out=$2 s
  for s in $(t17_steps "$j"); do echo "$s" >> "$out/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(t17_steps "$j")" ] && return 0; sleep 5; done
  log "t17: own steps still alive after 60 s"; return 1
}

# Launch-shell variables a top-level srun would inherit and that could shrink a step's CPU set.
t17_clean_launch_shell() {
  local v
  for v in SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE \
           $(env | grep -oE '^SLURM_CPU_BIND[A-Z_]*'); do unset "$v"; done
  unset CUDA_HOME CUDA_PATH FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED FLASH_ATTENTION_CUTE_DSL_CACHE_DIR PYTHONPATH
}

# Recorded at the start of every step. Role labels only (node-a / node-b), never host names or hashes.
T17_REC='echo "role=$T17_ROLE date=$(date -u +%FT%TZ)"; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/self/status; echo "nproc $(nproc)"'

# One snapshot of a node: load, top CPU users, and every tracked process of this account with its
# cpuset, threads, OMP_NUM_THREADS, the rl_engine root on PYTHONPATH and mapped rl_engine/_C*.so.
T17_SNAP='echo "== $(date -u +%FT%TZ) role=$T17_ROLE"; uptime; echo "-- top 10 by CPU"
ps -eo pid,nlwp,psr,pcpu,comm --sort=-pcpu | head -11
for p in $(pgrep -u "$USER" -f "rpc_server|orchestrators\.areal\.worker|ray::|vllm|run_trainer|raylet|gcs_server"); do
  [ "$p" = "$$" ] && continue; grep -q "top 10 by CPU" /proc/$p/cmdline 2>/dev/null && continue
  echo "-- pid $p"; ps -o pid,nlwp,psr,pcpu,comm -p "$p" | tail -n +2
  grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/$p/status 2>/dev/null
  tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -E "^OMP_NUM_THREADS=" | sed "s/^/env /"
  tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -E "^PYTHONPATH=" | tr ":" "\n" | grep -c "$T17_TREE" | sed "s/^/t17_tree_on_pythonpath /"
  grep -oE "/[^ ]*/rl_engine/_C[^ /]*\.so" /proc/$p/maps 2>/dev/null | sort -u | grep -c "$T17_TREE" | sed "s/^/t17_c_ext_mapped /"
done'

# Environment of every step that imports the bundle: no SLURM step variables, no CUDA_HOME leak
# (the bundle's cluster_env.sh picks its CUDA), the t17 tree first on PYTHONPATH.
t17_bundle_env() {
  local v
  for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
  unset CUDA_HOME CUDA_PATH FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED
  # shellcheck disable=SC1091
  source "$T17_BUNDLE_SCRIPTS/cluster_env.sh" >/dev/null
  # shellcheck disable=SC1091
  source "$AREAL_BUNDLE/activate.sh" >/dev/null
  export PYTHONPATH="$T17_TREE${PYTHONPATH:+:$PYTHONPATH}"
}
