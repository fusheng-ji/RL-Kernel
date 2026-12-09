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
# PB's time limit uses this B1/B0 step-time ratio instead of the protocol's prototype estimate (1.27):
# attempt 1 (2026-12-04) measured 1.40 over updates 1-27 (windows 1.33-1.49), which at 1.27 left B1
# ~4 % under its limit. The ratio sets only the limit and the fit check, never the run or the report.
T18_PB_LIMIT_RATIO=${T18_PB_LIMIT_RATIO:-1.6}
export T18_PB_LIMIT_RATIO

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$T18_OUT/t18.log" >&2; }

# Seeds 2 and 3 of pilot a (the no_gain outcome's multi-seed check) run on protocol_v0_pilot_a_seeds.yaml:
# the tree's protocol_v0.yaml with phases.pilot_a.seeds [1] -> [1, 2, 3] and nothing else (plus its
# '# t18-seeds:' header). t18_seed_protocol checks exactly that against a tree's protocol and appends
# both sha256 to RECORD. usage: t18_seed_protocol DERIVED TREE_PROTOCOL RECORD
T18_SEED_PROTOCOL=$T18_HERE/protocol_v0_pilot_a_seeds.yaml
t18_seed_protocol() {
  python3 - "$1" "$2" >> "$3" <<'PY'
import hashlib, sys
derived, tree = sys.argv[1:3]
d, t = open(derived).read(), open(tree).read()
body = "".join(line for line in d.splitlines(True) if not line.startswith("# t18-seeds:"))
block = "  pilot_a:\n    arms: [B0, B1]\n    rollout_mode: async\n    steps: 300\n    seeds: [1]\n"
ok = t.count(block) == 1 and body == t.replace(block, block.replace("seeds: [1]\n", "seeds: [1, 2, 3]\n"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"{'OK' if ok else 'DIFFERS'} protocol_v0_pilot_a_seeds.yaml sha256 {sha(derived)} = tree protocol_v0.yaml "
      f"sha256 {sha(tree)} with phases.pilot_a.seeds [1] -> [1, 2, 3] only")
sys.exit(0 if ok else 1)
PY
}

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
