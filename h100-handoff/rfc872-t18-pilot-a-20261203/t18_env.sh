# shellcheck shell=bash
# Settings and helpers shared by the t18_*.sh scripts. Source it; do not run it.
# Task 18 (pilot a, B1 strict) runs on the task 17 package's bundle, data, model, pins and B0 runs:
# set the task 17 variables exactly as for t17_*.sh (README step 0), plus T18_OUT.

T18_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T17_PKG_DIR=$(cd "$T18_HERE/../rfc872-t17-baseline-20261201" && pwd)
# shellcheck disable=SC1091
source "$T17_PKG_DIR/t17_env.sh"   # AREAL_BUNDLE, T17_BUNDLE_SCRIPTS, T17_OUT, T17_MODEL, T17_TREE, T17_DATA, helpers
: "${T18_OUT:?set T18_OUT to a new output root on the shared filesystem (not T17_OUT, not the home quota)}"
[ "$T18_OUT" != "$T17_OUT" ] || { echo "T18_OUT must differ from T17_OUT" >&2; return 1 2>/dev/null || exit 1; }
T18_TREE=${T18_TREE:-$T18_OUT/trees/rlk-t18}           # checkout of handoff/h100-rfc872-t18-pilot-a-20261203
T18_B0_RUNS=${T18_B0_RUNS:-$T17_OUT/runs}               # the task 17 runs: S0-smoke-B0, pilot_a-B0-s1
T18_RAY_PORT=${RAY_PORT:-26379}
export T18_HERE T17_PKG_DIR T18_OUT T18_TREE T18_B0_RUNS T18_RAY_PORT
# The kernels/runtime B1 must run: the round-1 code, as task 17's B0.
T18_ROUND1_BASE=9e06492bc
T18_KERNEL_PATHS=(csrc setup.py build_tools rl_engine/backends rl_engine/integrations/engines rl_engine/integrations/common rl_engine/distributed)
# The RL-Kernel revision keys that differ between the t17 and t18 trees by construction (the t18 tree
# only adds files; t18_build.sh proves it and copies t17's built _C, so the _C hash is not among them).
T18_ALLOWED_REVISION_KEYS=(rl_kernel.git rl_kernel.tree_id)

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$T18_OUT/t18.log" >&2; }

# Every step of this package is named t18_*, so stopping never touches anything else (t17_* included).
t18_steps() { squeue -h -s -j "$1" -o '%i|%j' | awk -F'|' '$2 ~ /^t18_/ {print $1}'; }
t18_stop() {
  local j=$1 out=$2 s
  for s in $(t18_steps "$j"); do echo "$s" >> "$out/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(t18_steps "$j")" ] && return 0; sleep 5; done
  log "t18: own steps still alive after 60 s"; return 1
}

# Snapshots as t17's, against the t18 tree.
T18_SNAP=${T17_SNAP//T17_TREE/T18_TREE}
T18_SNAP=${T18_SNAP//t17_tree_on_pythonpath/t18_tree_on_pythonpath}
T18_SNAP=${T18_SNAP//t17_c_ext_mapped/t18_c_ext_mapped}

# As t17_bundle_env, with the t18 tree (not the t17 tree) first on PYTHONPATH.
t18_bundle_env() {
  local v
  for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
  unset CUDA_HOME CUDA_PATH FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED
  # shellcheck disable=SC1091
  source "$T17_BUNDLE_SCRIPTS/cluster_env.sh" >/dev/null
  # shellcheck disable=SC1091
  source "$AREAL_BUNDLE/activate.sh" >/dev/null
  export PYTHONPATH="$T18_TREE${PYTHONPATH:+:$PYTHONPATH}"
}
