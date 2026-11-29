#!/usr/bin/env bash
# The joint AReaL re-run, in priority order. One run at a time; each run gets a fresh Ray cluster.
# Stops at the first run that is not TRUSTED, at a failed layout gate, or when the next run does not
# fit into the allocation's remaining time. Re-running the script skips runs that are already TRUSTED.
# usage (login shell): bash rr_queue.sh JOB [TIER ...]      tiers: A B C1 D C2 E (default: A B C1 D C2)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
J=${1:?job}; shift
TIERS=${*:-A B C1 D C2}
# Actor node for every run after the layout pair: head = the driver's node (node-a), vLLM on node-b.
ACT=${RR_ACTOR_NODE:-head}

# id | tree | actor node | minutes (estimate, for the time check) | verify args
plan() {
  case $1 in
    A) cat <<EOF
A1-pair-actor-head|round1|head|15|--mode sync --arms native --steps 4
A2-pair-actor-worker|round1|worker|15|--mode sync --arms native --steps 4
EOF
    ;;
    B) cat <<EOF
S1-sync-native|round1|$ACT|17|--mode sync --arms native --native-observe --steps 10
S2-sync-native-fused|round1|$ACT|16|--mode sync --arms native --native-observe --native-rope-fusion --steps 10
S3-sync-rlk-round1|round1|$ACT|20|--mode sync --arms rlkernel --steps 10
S4-sync-rlk-before|before|$ACT|35|--mode sync --arms rlkernel --steps 10
EOF
    ;;
    C1) cat <<EOF
P1-profile-native|round1|$ACT|30|--mode sync --arms native --steps 4 --profile-steps 3
P2-profile-native-fused|round1|$ACT|30|--mode sync --arms native --native-rope-fusion --steps 4 --profile-steps 3
EOF
    ;;
    D) cat <<EOF
Y1-async-rlk-before|before|$ACT|33|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
Y2-async-rlk-round1|round1|$ACT|20|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
Y3-async-native-fused|round1|$ACT|14|--mode async --arms native --native-rope-fusion --max-offpolicyness 1 --steps 10
Y4-async-native|round1|$ACT|15|--mode async --arms native --max-offpolicyness 1 --steps 10
EOF
    ;;
    C2) cat <<EOF
P3-profile-rlk-round1|round1|$ACT|35|--mode sync --arms rlkernel --steps 4 --profile-steps 3
P4-profile-rlk-before|before|$ACT|40|--mode sync --arms rlkernel --steps 4 --profile-steps 3
EOF
    ;;
    E) cat <<EOF
S2b-sync-native-fused-repeat|round1|$ACT|16|--mode sync --arms native --native-observe --native-rope-fusion --steps 10
S1b-sync-native-repeat|round1|$ACT|17|--mode sync --arms native --native-observe --steps 10
EOF
    ;;
    *) echo "unknown tier $1" >&2; return 1 ;;
  esac
}

remaining_min() {  # squeue %L: [days-]hours:minutes:seconds, or minutes:seconds
  local l; l=$(squeue -h -j "$J" -o '%L'); local d=0 h=0 m=0
  [[ $l == *-* ]] && { d=${l%%-*}; l=${l#*-}; }
  IFS=: read -r a b c <<<"$l"; if [ -n "${c:-}" ]; then h=$a; m=$b; else m=$a; fi
  echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m ))
}

pair_gate() {  # actor-on/actor-off pair: |train_step difference| must be <= 5%
  python3 - "$RR_OUT/runs/A1-pair-actor-head/check.json" "$RR_OUT/runs/A2-pair-actor-worker/check.json" <<'PY'
import json, sys
a, b = (json.load(open(p))["perf"]["means"]["train_step"] for p in sys.argv[1:3])
d = (a - b) / b
print(f"pair gate: actor on driver node {a:.3f} s, off {b:.3f} s, difference {d:+.1%}")
sys.exit(0 if abs(d) <= 0.05 else 1)
PY
}

log "rr_queue start: tiers=$TIERS actor_node=$ACT"
for tier in $TIERS; do
  while IFS='|' read -r id tree act mins vargs; do
    [ -n "$id" ] || continue
    if [ -e "$RR_OUT/runs/$id" ]; then
      if grep -q '"verdict": "TRUSTED"' "$RR_OUT/runs/$id/check.json" 2>/dev/null; then log "skip $id (trusted)"; continue; fi
      log "STOP: runs/$id exists but is not trusted; move it to not-green/ with a reason first"; exit 1
    fi
    left=$(remaining_min)
    if [ "$left" -lt $(( mins + 10 )) ]; then
      log "STOP: $id needs ~${mins} min, ${left} min left in the allocation"; exit 3
    fi
    # shellcheck disable=SC2086
    bash "$D/rr_run.sh" "$J" "$id" "$tree" "$act" $vargs </dev/null || { log "STOP: $id not trusted (runs/$id/check.json)"; exit 1; }
  done < <(plan "$tier")
  if [ "$tier" = A ]; then
    pair_gate | tee -a "$RR_OUT/rr.log" || { log "STOP: layout pair differs by more than 5%"; exit 2; }
  fi
done
log "rr_queue done: tiers=$TIERS"
