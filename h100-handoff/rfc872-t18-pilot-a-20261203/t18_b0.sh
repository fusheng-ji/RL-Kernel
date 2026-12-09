#!/usr/bin/env bash
# B0 of pilot a for another seed (the protocol's no_gain follow-up: seeds 2, 3), with task 17's
# scripts, tree, model, data and pins, into a fresh output root. In order:
#   PA pilot_a B0 seed T18_SEED (300 async) -> EA its evaluation (base + 30 checkpoints).
# Only the seed and the output root differ from task 17's pilot_a-B0-s1. B1 of the same seed then
# runs with t18_queue.sh (T18_SEED, T18_B0_RUNS=$T18_B0_OUT/runs), matched against this run.
# usage (login shell, setsid nohup): T18_SEED=2 T18_B0_OUT=DIR bash t18_b0.sh JOB [STAGE ...]   stages: PA EA
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t18_env.sh"
J=${1:?job}; shift
STAGES=${*:-PA EA}
SEED=${T18_SEED:?set T18_SEED to 2 or 3}
[ "$SEED" != 1 ] || { log "STOP: seed 1 is task 17's run; t18_b0.sh is for other seeds"; exit 2; }
: "${T18_B0_OUT:?set T18_B0_OUT to a fresh output root for the B0 runs (inside T18_OUT)}"
[ "$T18_B0_OUT" != "$T17_OUT" ] || { log "STOP: T18_B0_OUT must not be T17_OUT"; exit 2; }
# protocol_v0.yaml registers only seed 1 for pilot_a: seeds 2 and 3 run on the derived file (t18_env.sh).
PROTOCOL=$T18_SEED_PROTOCOL  # T17_PROTOCOL (seed 1's file) is ignored here
PA_S1=$T17_OUT/runs/pilot_a-B0-s1
ID=pilot_a-B0-s$SEED
# B0's limit: task 17's pilot_a-B0-s1 record x T18_B0_LIMIT_RATIO (+15 %); another seed can grow its
# responses differently, so 1.3 (446 min from s1's 297).
T18_B0_LIMIT_RATIO=${T18_B0_LIMIT_RATIO:-1.3}

# t17_run.sh / t17_eval.sh / t17_check.py read T17_OUT for pins.json and runs/: point them at the
# fresh root, with task 17's pins and the task 17 tree and data kept explicitly.
mkdir -p "$T18_B0_OUT/runs"
[ -f "$T18_B0_OUT/pins.json" ] || cp "$T17_OUT/pins.json" "$T18_B0_OUT/pins.json"
cmp -s "$T17_OUT/pins.json" "$T18_B0_OUT/pins.json" || { log "STOP: $T18_B0_OUT/pins.json differs from task 17's"; exit 1; }
b0env=(env T17_OUT="$T18_B0_OUT" T17_TREE="$T17_TREE" T17_DATA="$T17_DATA")
t18_seed_protocol "$PROTOCOL" "$T17_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml" \
  "$T18_B0_OUT/protocol-seeds.txt" || { log "STOP: $(tail -1 "$T18_B0_OUT/protocol-seeds.txt")"; exit 1; }
trusted() { grep -q '"verdict": "TRUSTED"' "$T18_B0_OUT/runs/$ID/check.json" 2>/dev/null; }

log "t18_b0 start: seed $SEED stages=$STAGES out=$(basename "$T18_B0_OUT") protocol=$(basename "$PROTOCOL")"
for stage in $STAGES; do
  case $stage in
    PA)
      if [ -e "$T18_B0_OUT/runs/$ID" ]; then
        trusted && { log "skip $ID (trusted)"; continue; }
        log "STOP: runs/$ID exists but is not trusted; move it to not-green/ with a reason first"; exit 1
      fi
      need=$(python3 "$D/t18_project.py" from-b0 "$PA_S1/run_record.json" 300 "$T18_B0_LIMIT_RATIO") \
        || { log "STOP: no task 17 pilot_a-B0-s1 record to project from"; exit 1; }
      left=$(remaining_min "$J")
      log "$ID: limit $need min (pilot_a-B0-s1 x $T18_B0_LIMIT_RATIO), plus ~95 min evaluation; $left min left"
      [ "$left" -ge $(( need + 110 )) ] || { log "STOP: $ID does not fit; report to the owner"; exit 3; }
      "${b0env[@]}" bash "$T17_PKG_DIR/t17_run.sh" "$J" "$ID" "$need" \
        --arm B0 --phase pilot_a --seed "$SEED" --protocol "$PROTOCOL" </dev/null
      trusted || { log "STOP: $ID not trusted ($(basename "$T18_B0_OUT")/runs/$ID/check.json)"; exit 1; }
      log "$ID done: TRUSTED"
      ;;
    EA)
      trusted || { log "STOP: EA needs a trusted $ID"; exit 1; }
      "${b0env[@]}" bash "$T17_PKG_DIR/t17_eval.sh" "$J" "$ID" --base --protocol "$PROTOCOL"
      n=$(find "$T18_B0_OUT/runs/$ID/eval" -name 'step_*.json' | wc -l)
      log "EA: $n eval files (expected 93 = 3 benchmarks x (base + 30 checkpoints))"
      [ "$n" = 93 ] || { log "STOP: EA incomplete"; exit 1; }
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
done
log "t18_b0 done: seed $SEED stages=$STAGES"
