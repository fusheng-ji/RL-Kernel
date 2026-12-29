#!/usr/bin/env bash
# The full comparison in one allocation, resumable across allocations:
#   S  smoke, once: seed 1 of every async arm, 3 short updates each, through the same launch path and
#      in its own root (smoke/). Every arm must end `done`.
#   Q  the queue: `full_comparison next` names the next run or evaluation, in plan order. A run starts
#      only if its time limit + 15 min fits in the allocation, an evaluation only if 1.2 x its
#      expected minutes fit.
#   R  `full_comparison check` (matched checks across arms and seeds, comparison.json)
# Exit 0 done; 3 next allocation (does not fit) or not pinned; 4 somebody has to look.
# Start it detached, never from a shell that can exit (README, step 3).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t20_env.sh"
J=${1:?job}; shift
STAGES=${*:-S Q R}
SMOKE_ROOT=$T20_OUT/smoke
SMOKE_ARGS=(--steps 3 --set max_new_tokens=1024 --set n_samples=4 --set batch_size=16 --set checkpoint_every=3)
problem=$(t20_tree_problem); [ -z "$problem" ] || { log "QUEUE STOP: NOT PINNED: $problem"; exit 3; }
tail -1 "$T20_OUT/prepare/prepare.log" 2>/dev/null | grep -q "PREPARE OK" || { log "QUEUE STOP: run t20.sh prepare first"; exit 3; }
full "$T20_OUT" gate || { log "QUEUE STOP: not pinned"; exit 3; }

next() {  # sets T20_KIND, T20_CELL, T20_RUN_ID, ... ; an answer that cannot be read stops the queue
  T20_KIND=""
  eval "$(full "$1" next --shell 2>>"$T20_OUT/queue-errors.log" | grep '^T20_')"
  [ -n "$T20_KIND" ] || { log "QUEUE STOP: no answer from full_comparison next (queue-errors.log)"; exit 4; }
}

train() {  # ROOT LIMIT_MIN [extra run_arm arguments]
  local root=$1 limit=$2 left run; shift 2
  run=$root/runs/$T20_RUN_ID
  left=$(remaining_min "$J")
  [ "$left" -ge $(( limit + 15 )) ] || { log "QUEUE STOP: $T20_RUN_ID needs up to $limit min (+15), $left min left: next allocation"; exit 3; }
  full "$root" start --cell "$T20_CELL" >> "$T20_OUT/queue-commands.log" 2>&1 || { log "QUEUE STOP: cannot start $T20_CELL"; exit 4; }
  log "$T20_RUN_ID ($T20_COUNTS_AS, limit $limit min, expected $T20_EXPECTED_MIN) start"
  bash "$D/t20_run.sh" "$J" "$root" "$T20_RUN_ID" "$limit" "$T20_EXPECT" "${T20_REFERENCE:--}" "$@" < /dev/null
  full "$root" finish --run-id "$T20_RUN_ID" 2>>"$T20_OUT/queue-errors.log" | grep '^\[full\]' | tee -a "$T20_OUT/t20.log"
  # The queue would start such a cell again at once, and again. A start-up problem needs a look first.
  [ -s "$run/launch/stats.jsonl" ] || { log "QUEUE STOP: $T20_RUN_ID ended before its first update; look at driver.log and logs/, then start the queue again"; exit 4; }
}

log "queue start: stages=$STAGES tree=$(cat "$T20_TREE/RLK_TREE_ID")"
for stage in $STAGES; do
  case $stage in
    S)
      [ -f "$SMOKE_ROOT/SMOKE_OK" ] && { log "S: smoke already OK"; continue; }
      while :; do
        next "$SMOKE_ROOT"
        [ "$T20_KIND" = train ] && [ "$T20_PHASE" = full_async ] && [ "$T20_SEED" = 1 ] || break
        train "$SMOKE_ROOT" 60 "${SMOKE_ARGS[@]}"
      done
      case $T20_KIND in blocked|running) log "QUEUE STOP: smoke $T20_RUN_ID: $T20_NOTE"; exit 4 ;; esac
      full "$SMOKE_ROOT" status 2>>"$T20_OUT/queue-errors.log" | grep '^|' > "$SMOKE_ROOT/status.txt"
      cells=$(grep -cE '^\| full_async-[^ ]*-s1 \|' "$SMOKE_ROOT/status.txt")
      ok=$(grep -cE '^\| full_async-[^ ]*-s1 \| done \|' "$SMOKE_ROOT/status.txt")
      [ "$cells" -ge 3 ] && [ "$ok" = "$cells" ] || { log "QUEUE STOP: smoke: $ok of $cells arms done (smoke/status.txt)"; exit 4; }
      full "$SMOKE_ROOT" check > "$SMOKE_ROOT/check.txt" 2>&1
      date -u +%FT%TZ > "$SMOKE_ROOT/SMOKE_OK"; log "S OK: $ok of $cells arms ran 3 updates, trusted and matched" ;;
    Q)
      [ -f "$SMOKE_ROOT/SMOKE_OK" ] || { log "QUEUE STOP: the smoke is not OK"; exit 4; }
      while :; do
        next "$T20_OUT"
        case $T20_KIND in
          train) train "$T20_OUT" "$T20_TIME_LIMIT_MIN" ;;
          eval)
            need=$(python3 -c 'import math,sys; print(math.ceil(float(sys.argv[1]) * 1.2))' "${T20_EXPECTED_MIN:-90}")
            left=$(remaining_min "$J")
            [ "$left" -ge "$need" ] || { log "QUEUE STOP: evaluation of $T20_RUN_ID needs $need min, $left left: next allocation"; exit 3; }
            bash "$D/t20_eval.sh" "$J" "$T20_OUT" "$T20_RUN_ID" < /dev/null || { log "QUEUE STOP: evaluation of $T20_RUN_ID could not start"; exit 4; }
            full "$T20_OUT" finish-eval --run-id "$T20_RUN_ID" 2>>"$T20_OUT/queue-errors.log" | grep '^\[full\]' | tee -a "$T20_OUT/t20.log" ;;
          blocked|running) log "QUEUE STOP: $T20_CELL ($T20_RUN_ID): $T20_NOTE"; exit 4 ;;
          done) log "Q: every run and evaluation is finished"; break ;;
          *) log "QUEUE STOP: full_comparison says $T20_KIND"; exit 3 ;;
        esac
      done ;;
    R)
      full "$T20_OUT" check > "$T20_OUT/check.txt" 2>&1 || { log "QUEUE STOP: check failed (check.txt)"; exit 4; }
      log "R: comparison.json, check.txt" ;;
    *) log "QUEUE STOP: unknown stage $stage"; exit 2 ;;
  esac
done
log "QUEUE DONE: stages=$STAGES"
