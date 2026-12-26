# shellcheck shell=bash
# Settings and helpers shared by the t19b_*.sh scripts. Source it; do not run it.
# Built on the smoke package next to it (unchanged): its environment, build, Ray start, import and
# version checks and redaction are used with this package's tree and output directory.

T19B_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SMOKE=$(cd "$T19B_HERE/../rfc872-t19-smoke-20261225" && pwd)
: "${T17_OUT:?set T17_OUT to the output root of task 17 (its data and pilot a B0)}"
: "${T19B_B1_RUN:?set T19B_B1_RUN to the directory of pilot a run pilot_a-B1-s1 (task 18)}"
: "${T19B_SMOKE_OUT:?set T19B_SMOKE_OUT to the T19S_OUT of the finished smoke}"
: "${T19B_RETIME_OUT:?set T19B_RETIME_OUT to the T19S_OUT of the finished re-time}"
: "${T19B_OUT:?set T19B_OUT to a new output root on the shared filesystem (not the home quota)}"
T17_DATA=${T17_DATA:-$T17_OUT/data}
T19B_B0_RUN=${T19B_B0_RUN:-$T17_OUT/runs/pilot_a-B0-s1}
T19B_TREE=${T19B_TREE:-$T19B_OUT/trees/rlk-t19b}
T19B_AREAL=${T19B_AREAL:-$T19B_OUT/trees/areal-pilot-b}  # checkout of fusheng-ji/AReaL rl-kernel-pilot-b
T19B_BRANCH=${T19B_BRANCH:-handoff/h100-rfc872-t19-pilot-b-20261226}

# Pins. The preset is task 14's (RL-Align/RL-Kernel#1453 at f8c1e9a2a); its sha256 covers the groups.
T19B_PRESET=relaxed-dense-v0
T19B_PRESET_SHA256=5d8f9dc8f5a5b5b8625fa9b76431edea75d2f0a6cc4cdab58ce133cf6cd4ccf4
T19B_SMOKE_COMMIT=7fb1de6244e3ed59e87b6be2731b5c809b1be5c6  # the code the smoke and the re-time ran
T19B_KERNEL_PATHS=(csrc setup.py build_tools rl_engine/kernels rl_engine/backends
  rl_engine/integrations/engines rl_engine/integrations/common rl_engine/distributed)

T19B_ID=pilot_b-B2-s1
T19B_LIMIT_MIN=${T19B_LIMIT_MIN:-548}      # 1.8 x pilot a's B0 (305 min)
T19B_EVAL_MIN=${T19B_EVAL_MIN:-110}        # needed for the evaluation (91 min in pilot a) + 20 %
T19B_PROJECT_AT=${T19B_PROJECT_AT:-20}     # project the run's length after this many updates

export T19S_OUT=$T19B_OUT T19S_TREE=$T19B_TREE T19S_AREAL=$T19B_AREAL T19S_BRANCH=$T19B_BRANCH
# shellcheck disable=SC1091
source "$SMOKE/t19s_env.sh"
T19B_PKG=$T19S_PKG
T19B_PROTOCOL=$T19B_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml
T19B_REF=$T19B_OUT/reference/pilot_a-B0-s1       # pilot a's B0, captured again (t19b_reference.py)
T19B_REF_TREE=$T19B_OUT/reference/b0-tree        # the RL-Kernel code it ran, with this capture.py
export T19B_HERE SMOKE T17_OUT T17_DATA T19B_OUT T19B_TREE T19B_AREAL T19B_BRANCH T19B_B0_RUN \
  T19B_B1_RUN T19B_SMOKE_OUT T19B_RETIME_OUT T19B_PRESET T19B_PRESET_SHA256 T19B_ID T19B_PKG \
  T19B_PROTOCOL T19B_REF T19B_REF_TREE T19B_LIMIT_MIN T19B_EVAL_MIN T19B_PROJECT_AT

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$T19B_OUT/t19b.log" >&2; }

# Every step of a run is named t19b_*, so stopping never touches anything else.
t19b_steps() { squeue -h -s -j "$1" -o '%i|%j' | awk -F'|' '$2 ~ /^t19b_/ {print $1}'; }
t19b_stop() {
  local j=$1 out=$2 s
  for s in $(t19b_steps "$j"); do echo "$s" >> "$out/cancelled-steps.txt"; scancel "$s"; done
  for _ in $(seq 1 12); do [ -z "$(t19b_steps "$j")" ] && return 0; sleep "${T19B_POLL:-5}"; done
  log "t19b: own steps still alive after 60 s"; return 1
}

_verdict() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict"))' "$1" 2>/dev/null; }

# Why the run may not start; empty when it may.
t19b_gate_problem() {
  local arm
  [ "$(git -C "$T19B_TREE" rev-parse --abbrev-ref HEAD 2>/dev/null)" = "$T19B_BRANCH" ] \
    || { echo "T19B_TREE is not on $T19B_BRANCH"; return; }
  [ -z "$(git -C "$T19B_TREE" status --porcelain --untracked-files=no)" ] || { echo "T19B_TREE has local changes"; return; }
  [ "$(realpath "$T19B_HERE")" = "$(realpath "$T19B_TREE/h100-handoff/rfc872-t19-pilot-b-20261226")" ] \
    || { echo "run the scripts of T19B_TREE itself"; return; }
  for arm in B0 B1 B2; do
    [ "$(_verdict "$T19B_SMOKE_OUT/runs/$arm/check.json")" = TRUSTED ] || { echo "the smoke's $arm is not TRUSTED"; return; }
  done
  case $(_verdict "$T19B_RETIME_OUT/retime.json") in
    KEEP) ;;
    RERUN) echo "the re-time says RERUN: B0 and B1 need a full rerun first, B2 cannot stand beside pilot a's"; return ;;
    *) echo "the re-time has no result (retime.json)"; return ;;
  esac
  git -C "$T19B_TREE" diff --quiet "$T19B_SMOKE_COMMIT" HEAD -- "${T19B_KERNEL_PATHS[@]}" 2>/dev/null \
    || echo "the kernel code differs from the smoke's and the re-time's ($T19B_SMOKE_COMMIT)"
}

# run_arm settings: the protocol's own, nothing else.
t19b_run_args() {
  T19B_ARGS=(--launcher adapter --phase pilot_b --seed 1 --protocol "$T19B_PROTOCOL"
    --model "$T17_MODEL" --data "$T17_DATA" --areal-root "$T19B_AREAL" --pins "$T19B_OUT/pins.json")
}

# pilot_a.py: preflight against pilot a's B0, run_arm, observed mismatches, matched check.
t19b_launch() {  # OUT_ROOT [options before --]
  local out=$1; shift
  t19b_run_args
  python -m "$T19B_PKG.pilot_a" --arm B2 --run-id "$T19B_ID" --out "$out" \
    --reference "$T19B_REF" --reference-tree "$T19B_REF_TREE" "$@" -- "${T19B_ARGS[@]}"
}
