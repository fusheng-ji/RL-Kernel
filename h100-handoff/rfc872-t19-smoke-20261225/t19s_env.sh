# shellcheck shell=bash
# Settings and helpers shared by the t19s_*.sh scripts. Source it; do not run it.
# Set the five required variables (README step 0) and keep them fixed for the whole package.

: "${AREAL_BUNDLE:?set AREAL_BUNDLE as task 17 and 18 used it (activate.sh, AReaL/)}"
: "${T17_BUNDLE_SCRIPTS:?set T17_BUNDLE_SCRIPTS as task 17 and 18 used it (start_ray.sh, cluster_env.sh)}"
: "${T17_MODEL:?set T17_MODEL to the Qwen3-8B-Base checkpoint of task 17}"
: "${T17_DATA:?set T17_DATA to the prepared data of task 17 (manifest.json, dapo-math-17k/)}"
: "${T19S_OUT:?set T19S_OUT to a new output root on the shared filesystem (not the home quota)}"
T17_AREAL_ROOT=${T17_AREAL_ROOT:-$AREAL_BUNDLE/AReaL}  # pilot a's AReaL, only compared
T19S_TREE=${T19S_TREE:-$T19S_OUT/trees/rlk-t19s}       # checkout of handoff/h100-rfc872-t20-full-comparison-20261229
T19S_AREAL=${T19S_AREAL:-$T19S_OUT/trees/areal-pilot-b} # checkout of fusheng-ji/AReaL rl-kernel-pilot-b
T19S_BRANCH=${T19S_BRANCH:-handoff/h100-rfc872-t20-full-comparison-20261229}
T19S_GROUPS=${T19S_GROUPS:-}                          # B2 by a group list instead of the protocol's preset
T19S_RAY_PORT=${RAY_PORT:-26379}
# The next five have the smoke's values by default. The re-time package sets others.
T19S_ARMS=${T19S_ARMS:-B0 B1 B2}
T19S_SCALE=${T19S_SCALE:-smoke}                        # smoke: short outputs; protocol: pilot a's settings
T19S_UPDATES=${T19S_UPDATES:-3}
T19S_CAP_MIN=${T19S_CAP_MIN:-45}                       # an arm is stopped after this many minutes
T19S_SNAP_UPDATES=${T19S_SNAP_UPDATES:-1000000}        # no process snapshot after this many updates
T19S_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T19S_PKG=rl_engine.integrations.orchestrators.areal.experiments.outcome
export AREAL_BUNDLE T17_BUNDLE_SCRIPTS T17_MODEL T17_DATA T17_AREAL_ROOT T19S_OUT T19S_TREE \
  T19S_AREAL T19S_BRANCH T19S_GROUPS T19S_RAY_PORT T19S_HERE T19S_PKG \
  T19S_ARMS T19S_SCALE T19S_UPDATES T19S_CAP_MIN T19S_SNAP_UPDATES

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$T19S_OUT/t19s.log" >&2; }

# The two nodes in scontrol order: node-a (Ray head, driver, Megatron), node-b (Ray worker, vLLM).
nodes_of() { scontrol show hostnames "$(squeue -h -j "$1" -o '%N')"; }

job_cpus_per_node() {  # NumCPUs / NumNodes for `srun -c`; empty unless the job has 2 nodes
  local info cpus nodes
  info=$(scontrol show job "$1")
  cpus=$(grep -oE 'NumCPUs=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  nodes=$(grep -oE 'NumNodes=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  [ -n "$cpus" ] && [ "$nodes" = 2 ] && echo $(( cpus / nodes ))
}

remaining_min() {  # squeue %L: [days-]hours:minutes:seconds, or minutes:seconds
  local l d=0 h=0 m=0 a b c; l=$(squeue -h -j "$1" -o '%L')
  [[ $l == *-* ]] && { d=${l%%-*}; l=${l#*-}; }
  IFS=: read -r a b c <<<"$l"; if [ -n "${c:-}" ]; then h=$a; m=$b; else m=$a; fi
  echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m ))
}

# Every step of this package is named t19s_*, so stopping never touches anything else.
t19s_steps() { squeue -h -s -j "$1" -o '%i|%j' | awk -F'|' '$2 ~ /^t19s_/ {print $1}'; }
t19s_stop() {
  local j=$1 out=$2 s
  for s in $(t19s_steps "$j"); do echo "$s" >> "$out/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(t19s_steps "$j")" ] && return 0; sleep 5; done
  log "t19s: own steps still alive after 60 s"; return 1
}

# Launch-shell variables that a top-level srun would inherit and that could shrink its CPU set.
t19s_clean_launch_shell() {
  local v
  for v in SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE \
           $(env | grep -oE '^SLURM_CPU_BIND[A-Z_]*'); do unset "$v"; done
  unset CUDA_HOME CUDA_PATH FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED PYTHONPATH
}

# Role labels only (node-a / node-b), never host names or hashes.
T19S_REC='echo "role=$T19S_ROLE date=$(date -u +%FT%TZ)"; grep -E "Cpus_allowed_list|Mems_allowed_list" /proc/self/status; echo "nproc $(nproc)"'

# One snapshot of a node: for every tracked process of this account, which checkout `areal` and
# `rl_engine` come from (the first PYTHONPATH entry that holds the package) and the mapped _C.
# run=yes: started by this package (its environment names T19S_OUT); only those are judged.
T19S_SNAP='echo "== $(date -u +%FT%TZ) role=$T19S_ROLE"
from() { tr "\0" "\n" < /proc/$1/environ 2>/dev/null | sed -n "s/^PYTHONPATH=//p" | tr ":" "\n" |
  while read -r e; do [ -n "$e" ] && [ -f "$e/$2/__init__.py" ] && { realpath "$e"; break; }; done; }
for p in $(pgrep -u "$USER" -f "rpc_server|ray::|vllm|run_trainer"); do
  grep -q "T19S_ROLE" /proc/$p/cmdline 2>/dev/null && continue
  a=$(from $p areal); r=$(from $p rl_engine)
  [ -z "$a$r" ] && continue
  [ "$a" = "$(realpath "$T19S_AREAL")" ] && a=pinned || a=${a:+other}
  [ "$r" = "$(realpath "$T19S_TREE")" ] && r=tree || r=${r:+other}
  tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qxF "T19S_OUT=$T19S_OUT" && o=yes || o=no
  echo "pid $p $(cat /proc/$p/comm 2>/dev/null) run=$o areal=${a:-none} rl_engine=${r:-none} c_ext_mapped=$(grep -oE "/[^ ]*/rl_engine/_C[^ /]*\.so" /proc/$p/maps 2>/dev/null | sort -u | grep -c "$T19S_TREE")"
done'

# Environment of every step that imports the bundle: no SLURM step variables, no CUDA_HOME leak, and
# this package's RL-Kernel tree and AReaL checkout ahead of whatever the bundle installed.
t19s_bundle_env() {
  local v
  for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
  unset CUDA_HOME CUDA_PATH FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED
  # shellcheck disable=SC1091
  source "$T17_BUNDLE_SCRIPTS/cluster_env.sh" >/dev/null
  # shellcheck disable=SC1091
  source "$AREAL_BUNDLE/activate.sh" >/dev/null
  export PYTHONPATH="$T19S_TREE:$T19S_AREAL${PYTHONPATH:+:$PYTHONPATH}"
}

# Run this script again as one step on node-a: t19s_as_step JOB STEP_NAME SCRIPT LOGFILE
t19s_as_step() {
  local j=$1 name=$2 script=$3 logfile=$4 cpn rc n
  mapfile -t n < <(nodes_of "$j"); cpn=$(job_cpus_per_node "$j")
  [ -n "$cpn" ] || { log "STOP: cannot read NumCPUs/NumNodes (2 nodes expected)"; return 1; }
  mkdir -p "$(dirname "$logfile")"
  t19s_clean_launch_shell
  srun --jobid="$j" --overlap -w "${n[0]}" --ntasks=1 -c "$cpn" -J "$name" \
    bash "$script" --inner > "$logfile" 2>&1
  rc=$?; log "$name exit=$rc (log: ${logfile#"$T19S_OUT"/})"; return $rc
}

# run_arm arguments of one arm: pilot a's S1 smoke settings, one checkpoint after the last update.
# Three updates, not two: every token of update 2 is stale, so update 3 is the first one that
# compares training with a rollout that ran on synchronised weights.
# A label may name a variant of an arm: B1-nocache (re-time package) is B1 without the cached cuBLASLt GEMM.
t19s_arm_args() {
  T19S_ARGS=(--arm "${1%%-*}" --phase pilot_a --seed 1 --launcher adapter --steps "$T19S_UPDATES")
  case $T19S_SCALE in
    smoke) T19S_ARGS+=(--set max_new_tokens=1024 --set n_samples=4 --set batch_size=16
      --set checkpoint_every="$T19S_UPDATES") ;;
    protocol) ;;
    *) echo "unknown T19S_SCALE $T19S_SCALE" >&2; return 2 ;;
  esac
  T19S_ARGS+=(
    --model "$T17_MODEL" --data "$T17_DATA" --areal-root "$T19S_AREAL" --pins "$T19S_OUT/pins.json")
  case $1 in
    B0|B1) ;;
    B1-nocache) T19S_ARGS+=(--set 'extra_env={"RL_KERNEL_DET_GEMM_LT_CACHE":"0"}') ;;
    B2) T19S_ARGS+=(--phase pilot_b); [ -z "$T19S_GROUPS" ] || T19S_ARGS+=(--groups "$T19S_GROUPS") ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}
