# shellcheck shell=bash
# Settings and helpers shared by the t20_*.sh scripts. Source it; do not run it.
# Built on the task 19 smoke package next to it (unchanged): its environment, Ray start, import and
# version checks, build and redaction are used with this package's tree and output directory.

T20_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SMOKE=$(cd "$T20_HERE/../rfc872-t19-smoke-20261225" && pwd)
: "${T17_OUT:?set T17_OUT to the output root of task 17 (its data and its two B0 runs)}"
: "${T20_OUT:?set T20_OUT to a new output root on the shared filesystem (not the home quota)}"
T17_DATA=${T17_DATA:-$T17_OUT/data}
T20_TREE=${T20_TREE:-$T20_OUT/trees/rlk-t20}          # the RL-Kernel checkout every arm runs
T20_AREAL=${T20_AREAL:-$T20_OUT/trees/areal-pilot-b}  # checkout of fusheng-ji/AReaL rl-kernel-pilot-b
T20_BRANCH=${T20_BRANCH:-handoff/h100-rfc872-t20-full-comparison-20261229}

# The pins (README "Gate"). Nothing starts until they are set and agree with each other.
T20_TREE_COMMIT=${T20_TREE_COMMIT:-}            # commit of T20_TREE
T20_PILOT_SUMMARY=${T20_PILOT_SUMMARY:-}        # task 19's pilot_summary.json, or instead of it:
T20_ARMS=${T20_ARMS:-}                          #   an explicit arm list (B1, B2 or B1,B2)
T20_ARMS_REASON=${T20_ARMS_REASON:-}            #   and who decided it, where
if [ -z "$T20_PILOT_SUMMARY$T20_ARMS" ]; then   # nothing given: the owner's decision
  T20_ARMS=B1,B2
  T20_ARMS_REASON="B1 and B2: decided by the owner of RFC 872 task 20 on 2026-12-29"
fi
T20_PRESET_SELECTION=${T20_PRESET_SELECTION:-}  # B2's preset from a run; empty: this tree's own preset
T20_PRESET_SHA256=5d8f9dc8f5a5b5b8625fa9b76431edea75d2f0a6cc4cdab58ce133cf6cd4ccf4  # relaxed-dense-v0
T20_ACCEPT_PROVISIONAL=${T20_ACCEPT_PROVISIONAL:-}  # accept a provisional decision: who, where

# Timing basis of the limits: B0 of task 17 (async 300 updates, sync 150), and per arm a run paired
# with the async one, e.g. "B1=<pilot_a-B1-s1/run_record.json> B2=<pilot_b-B2-s1/run_record.json>".
T20_B0_ASYNC_RECORD=${T20_B0_ASYNC_RECORD:-$T17_OUT/runs/pilot_a-B0-s1/run_record.json}
T20_B0_SYNC_RECORD=${T20_B0_SYNC_RECORD:-$T17_OUT/runs/full_sync_control-B0-s1/run_record.json}
T20_TARGET_RECORD=${T20_TARGET_RECORD:-$T20_B0_ASYNC_RECORD}  # the frozen targets come from it
T20_RATIO_RECORDS=${T20_RATIO_RECORDS:-}
T20_PROJECT_AT=${T20_PROJECT_AT:-20}            # project a run's length after this many updates

# The smoke package's names for the same things. Its own defaults (groups, scale) are not used.
export T19S_OUT=$T20_OUT T19S_TREE=$T20_TREE T19S_AREAL=$T20_AREAL T19S_BRANCH=$T20_BRANCH
# shellcheck disable=SC1091
source "$SMOKE/t19s_env.sh"
T20_PKG=$T19S_PKG
T20_FC=$T20_PKG.full_comparison
T20_PROTOCOL=$T20_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml
export T20_HERE SMOKE T17_OUT T17_DATA T20_OUT T20_TREE T20_AREAL T20_BRANCH T20_TREE_COMMIT \
  T20_PILOT_SUMMARY T20_ARMS T20_ARMS_REASON T20_PRESET_SELECTION T20_PRESET_SHA256 T20_ACCEPT_PROVISIONAL \
  T20_B0_ASYNC_RECORD T20_B0_SYNC_RECORD T20_TARGET_RECORD T20_RATIO_RECORDS T20_PROJECT_AT \
  T20_PKG T20_FC T20_PROTOCOL

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$T20_OUT/t20.log" >&2; }

# Every step of a run is named t20_*, so stopping never touches anything else.
t20_steps() { squeue -h -s -j "$1" -o '%i|%j' | awk -F'|' '$2 ~ /^t20_/ {print $1}'; }
t20_stop() {
  local j=$1 out=$2 s
  for s in $(t20_steps "$j"); do echo "$s" >> "$out/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(t20_steps "$j")" ] && return 0; sleep "${T20_POLL:-5}"; done
  log "t20: own steps still alive after 60 s"; return 1
}

# Why T20_TREE is not the pinned tree; empty when it is.
t20_tree_problem() {
  local want
  [ -n "$T20_TREE_COMMIT" ] || { echo "T20_TREE_COMMIT is not set"; return; }
  want=$(git -C "$T20_TREE" rev-parse -q --verify "$T20_TREE_COMMIT^{commit}" 2>/dev/null) \
    || { echo "T20_TREE does not have commit $T20_TREE_COMMIT"; return; }
  [ "$(git -C "$T20_TREE" rev-parse HEAD)" = "$want" ] || { echo "T20_TREE is not at $T20_TREE_COMMIT"; return; }
  [ -z "$(git -C "$T20_TREE" status --porcelain --untracked-files=no)" ] || { echo "T20_TREE has local changes"; return; }
  [ "$(realpath "$T20_HERE")" = "$(realpath "$T20_TREE/h100-handoff/rfc872-t20-full-comparison-20261226")" ] \
    || echo "run the scripts of T20_TREE itself"
}

# run_arm settings that every arm and seed share. The phase, arm and seed come from the queue.
t20_run_args() {
  T20_ARGS=(--launcher adapter --protocol "$T20_PROTOCOL" --model "$T17_MODEL" --data "$T17_DATA"
    --areal-root "$T20_AREAL" --pins "$T20_OUT/pins.json")
}

# full_comparison COMMAND of one root: full ROOT COMMAND [ARGS]. Not from the caller's directory:
# `python -m` looks there first, and it could be another RL-Kernel checkout.
full() {
  local root=$1 cmd=$2; shift 2
  (t19s_bundle_env; cd "$T20_OUT" || exit 1; python -m "$T20_FC" "$cmd" --root "$root" --protocol "$T20_PROTOCOL" "$@")
}
