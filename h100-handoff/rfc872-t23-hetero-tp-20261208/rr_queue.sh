#!/usr/bin/env bash
# The task-23 heterogeneous-TP probe, in priority order. One run at a time; each run gets a fresh Ray
# cluster. A run marked `stop` ends the queue when it is not TRUSTED (rr_check.py: the run itself is
# unusable); a run marked `go` is kept and the queue goes on. Since the 2026-12-09 re-queue only the
# reference A0 is `stop`, so a failed fix run (A2, A3, ...) does not cost tiers B and C; the queue
# stops instead after 3 runs in a row that are not TRUSTED (the allocation itself is likely broken).
# A TRUSTED run whose consistency result differs from its expectation is a finding, not a failure:
# the queue goes on and rr_table.py shows it. The queue also stops when the next run does not fit
# into the allocation's remaining time. Re-running the script skips runs that already have a result.
# usage (login shell): bash rr_queue.sh JOB [TIER ...]      tiers: A B C S M (default: A B C)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
J=${1:?job}; shift
TIERS=${*:-A B C}
# Actor on the driver's node (node-a) and vLLM on node-b, as in the 2026-11-29 re-run.
ACT=${RR_ACTOR_NODE:-head}

# Canonical layouts. C4: one value >= both TPs (task 23's proposal). C8: the VIME H100 matrix value.
# Canonical vocab = the physical padded vocab of both sides: Qwen3-8B vocab_size 151936. This launcher
# pads neither side (verify passes padded = config vocab; head.py checks local x TP == it), and 151936
# divides by 4 and 8. A canonical vocab above the physical one (VIME's 128 * C padding: 152064 for C4)
# makes every strict logp call all-gather and pad the full-vocab logits of a whole micro-batch; that
# OOMed A2 in ppo_update on 2026-12-09. C4P keeps that layout for one small recorded run (C4-pad-...).
VOCAB=151936
C4="--env RL_KERNEL_STRICT_CANONICAL_TP=4 --env RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE=$VOCAB"
C8="--env RL_KERNEL_STRICT_CANONICAL_TP=8 --env RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE=$VOCAB"
C4P="--env RL_KERNEL_STRICT_CANONICAL_TP=4 --env RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE=152064"
SMALL="--batch-size 4 --n-samples 2 --max-new-tokens 512"
# Tier S (r3): train TP2 needs a smaller micro-batch. SMALL is about 5k tokens per micro-batch (one
# micro-batch per step), TINY about 2.5k. Estimate for train TP2 at step 2 (Adam state resident): about
# 70 GiB fixed + 4-5 MiB per token, so C1 should fit at TINY and is tight at SMALL (S8 records it).
TINY="--batch-size 2 --n-samples 2 --max-new-tokens 512"
REV="--train-tp 2 --rollout-tp 4"
# Tier M (r4): mixed-version continuation on the tier S layouts. Async, 10 steps, off-policyness 1, so
# sequences in flight at a weight update continue under the new version. ASYNC_S is batch 2 x 2 samples
# x 1024 new tokens, about 4.7k tokens per micro-batch (below SMALL's ~5k, which fit train TP2 in S8).
# Longer generations keep more sequences in flight at each update. The analysis needs a minimum of
# same-version tokens (default 10k); 10 steps at this size give about 41k compared tokens in all, so
# the floor is 1000 as in C3.
ASYNC="--mode async --arms rlkernel --steps 10 --max-offpolicyness 1 --min-same-version-tokens 1000"
ASYNC_S="--batch-size 2 --n-samples 2 --max-new-tokens 1024"
CP="--train-tp 2 --train-cp 2 --rollout-tp 4"
SYNC="--mode sync --arms rlkernel --steps 3"
R2="--train-tp 4 --rollout-tp 2 --rollout-dp 2"
R1="--train-tp 4 --rollout-tp 1 --rollout-dp 4"

# id | expect | stop/go | minutes (estimate, for the time check) | verify args
plan() {
  case $1 in
    A) cat <<PLAN
A0-ref-t4r4-noC|clean|stop|15|$SYNC
A1-neg-t4r2-noC|diverge|go|15|$SYNC $R2
A2-fix-t4r2-C4|clean|go|15|$SYNC $R2 $C4
A3-fix-t4r2-C8|clean|go|15|$SYNC $R2 $C8
PLAN
    ;;
    B) cat <<PLAN
B1-fix-t4r1-C4|clean|go|15|$SYNC $R1 $C4
B2-neg-t4r1-noC|diverge|go|15|$SYNC $R1
B3-ref-t4r4-C4|clean|go|15|$SYNC $C4
B4-async-t4r2-C4|clean|go|25|--mode async --arms rlkernel --steps 10 --max-offpolicyness 1 $R2 $C4
PLAN
    ;;
    C) cat <<PLAN
C1-rev-t2r4-C4|record|go|20|$SYNC --train-tp 2 --rollout-tp 4 $C4
C2-cp-t2c2r4-C4|record|go|20|$SYNC --train-tp 2 --train-cp 2 --rollout-tp 4 $C4
C4-pad-t4r2-C4P-small|record|go|15|$SYNC $R2 $C4P $SMALL
C3-mixed-t4r4-async|record|go|30|--mode async --arms rlkernel --steps 10 --max-offpolicyness 2 --max-new-tokens 2048 --batch-size 8 --min-same-version-tokens 1000
PLAN
    ;;
    S) cat <<PLAN
S1-rev-t2r4-C4-tiny|clean|go|15|$SYNC $REV $C4 $TINY
S2-cp-t2c2r4-C4-small|clean|go|15|$SYNC $CP $C4 $SMALL
S3-ref-t4r1-C4-small|clean|go|15|$SYNC $R1 $C4 $SMALL
S4-rev-t2r4-noC-tiny|diverge|go|15|$SYNC $REV $TINY
S5-cp-t2c2r4-noC-small|diverge|go|15|$SYNC $CP $SMALL
S6-ref-t4r1-C4-tiny|clean|go|15|$SYNC $R1 $C4 $TINY
S7-cp-t2c2r4-C4-tiny|clean|go|15|$SYNC $CP $C4 $TINY
S8-rev-t2r4-C4-small|record|go|15|$SYNC $REV $C4 $SMALL
PLAN
    ;;
    M) cat <<PLAN
M1-async-rev-t2r4-C4|mixed|go|20|$ASYNC $REV $C4 $ASYNC_S
M2-async-cp-t2c2r4-C4|mixed|go|20|$ASYNC $CP $C4 $ASYNC_S
M3-async-rev-t2r4-noC|diverge|go|20|$ASYNC $REV $ASYNC_S
M4-async-cp-t2c2r4-noC|diverge|go|20|$ASYNC $CP $ASYNC_S
M5-c8-rev-t2r4-C8-tiny|clean|go|15|$SYNC $REV $C8 $TINY
M6-c8-cp-t2c2r4-C8-tiny|clean|go|15|$SYNC $CP $C8 $TINY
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
bad_in_row=0
for tier in $TIERS; do
  while IFS='|' read -r id expect policy mins vargs; do
    [ -n "$id" ] || continue
    if [ -e "$RR_OUT/runs/$id" ]; then
      if grep -q '"verdict": "TRUSTED"' "$RR_OUT/runs/$id/check.json" 2>/dev/null; then log "skip $id (trusted)"; continue; fi
      if [ "$policy" = go ] && [ -s "$RR_OUT/runs/$id/check.json" ]; then log "skip $id (kept, not trusted)"; continue; fi
      log "STOP: runs/$id exists but is not trusted; move it to not-green/ with a reason first"; exit 1
    fi
    left=$(remaining_min)
    if [ "$left" -lt $(( mins + 10 )) ]; then
      log "STOP: $id needs ~${mins} min, ${left} min left in the allocation"; exit 3
    fi
    # Per-run cap: twice the estimate plus 10 min (rr_run.sh also stops on OOM or a stalled step).
    # shellcheck disable=SC2086
    if ! RR_RUN_MAX=$(( (2 * mins + 10) * 60 )) bash "$D/rr_run.sh" "$J" "$id" "$expect" "$ACT" $vargs </dev/null; then
      if [ "$policy" = stop ]; then log "STOP: $id not trusted (runs/$id/check.json)"; exit 1; fi
      bad_in_row=$(( bad_in_row + 1 ))
      if [ $bad_in_row -ge 3 ]; then log "STOP: 3 runs in a row not trusted, last $id"; exit 1; fi
      log "$id not trusted; kept (policy go), queue continues"
    else
      bad_in_row=0
    fi
  done < <(plan "$tier")
done
log "rr_queue done: tiers=$TIERS"
