#!/usr/bin/env bash
# The task-22 A/B, in priority order. One run at a time; each run gets a fresh Ray cluster.
# Stops at the first run that is not TRUSTED, or when the next run does not fit into the allocation's
# remaining time. Re-running the script skips runs that are already TRUSTED.
# usage (login shell): bash rr_queue.sh JOB [TIER ...]      tiers: B D C E R F H (default: B D C)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
J=${1:?job}; shift
TIERS=${*:-B D C}
# Actor on the driver's node (node-a) and vLLM on node-b, as in the 2026-11-29 re-run.
ACT=${RR_ACTOR_NODE:-head}

# id | tree | actor node | minutes (estimate, for the time check) | verify args
plan() {
  case $1 in
    B) cat <<PLAN
SB-sync-strict-before|before|$ACT|20|--mode sync --arms rlkernel --steps 10
SA-sync-strict-after|after|$ACT|20|--mode sync --arms rlkernel --steps 10
SN-sync-native-fused|after|$ACT|16|--mode sync --arms native --native-observe --native-rope-fusion --steps 10
PLAN
    ;;
    D) cat <<PLAN
YA-async-strict-after|after|$ACT|20|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
YB-async-strict-before|before|$ACT|20|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
YN-async-native-fused|after|$ACT|14|--mode async --arms native --native-rope-fusion --max-offpolicyness 1 --steps 10
PLAN
    ;;
    C) cat <<PLAN
PA-profile-strict-after|after|$ACT|35|--mode sync --arms rlkernel --steps 4 --profile-steps 3
PB-profile-strict-before|before|$ACT|35|--mode sync --arms rlkernel --steps 4 --profile-steps 3
PLAN
    ;;
    E) cat <<PLAN
SA2-sync-strict-after-repeat|after|$ACT|20|--mode sync --arms rlkernel --steps 10
SB2-sync-strict-before-repeat|before|$ACT|20|--mode sync --arms rlkernel --steps 10
PLAN
    ;;
    R) cat <<PLAN
YB2-async-strict-before-repeat|before|$ACT|20|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
YA2-async-strict-after-repeat|after|$ACT|20|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
PLAN
    ;;
    F) cat <<PLAN
SF-sync-strict-fix|fix|$ACT|20|--mode sync --arms rlkernel --steps 10
SA3-sync-strict-after-r3|after|$ACT|20|--mode sync --arms rlkernel --steps 10
SN3-sync-native-fused-r3|fix|$ACT|16|--mode sync --arms native --native-observe --native-rope-fusion --steps 10
PLAN
    ;;
    H) cat <<PLAN
YF-async-strict-fix|fix|$ACT|20|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
YA3-async-strict-after-r3|after|$ACT|20|--mode async --arms rlkernel --max-offpolicyness 1 --steps 10
YN3-async-native-fused-r3|fix|$ACT|14|--mode async --arms native --native-rope-fusion --max-offpolicyness 1 --steps 10
PLAN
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
done
log "rr_queue done: tiers=$TIERS"
