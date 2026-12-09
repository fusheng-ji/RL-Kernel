#!/usr/bin/env bash
# Pilot a, arm B1 (RFC #872 task 18), after task 17's package has run B0, in order:
#   S1 smoke (B1, task 17's S0 settings, matched against S0-smoke-B0) ->
#   PB pilot_a B1 seed 1 (300 async, matched against pilot_a-B0-s1) -> EB its evaluation ->
#   R  the pilot-a report (B0 vs B1).
# Another seed (T18_SEED=2 or 3): run t18_b0.sh first (B0 of that seed into T18_B0_OUT), then this
# script's PB EB R with T18_B0_RUNS=$T18_B0_OUT/runs; S1 is seed 1's smoke and is not needed.
# One run at a time, fresh Ray each. Stops at the first run that is not TRUSTED or when the next stage
# does not fit the allocation. Re-running skips TRUSTED runs and finished evaluation files.
# usage (login shell, in tmux): bash t18_queue.sh JOB [STAGE ...]   stages: S1 PB EB R
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t18_env.sh"
J=${1:?job}; shift
STAGES=${*:-S1 PB EB R}
SEED=${T18_SEED:-1}
PROTOCOL=${T17_PROTOCOL:-$T18_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml}
if [ "$SEED" != 1 ]; then  # protocol_v0.yaml registers only seed 1 for pilot_a (t18_env.sh)
  PROTOCOL=$T18_SEED_PROTOCOL  # T17_PROTOCOL (seed 1's file) is ignored here
  t18_seed_protocol "$PROTOCOL" "$T18_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml" \
    "$T18_OUT/protocol-seeds.txt" || { log "STOP: $(tail -1 "$T18_OUT/protocol-seeds.txt")"; exit 1; }
fi
SMOKE=$T17_OUT/smoke_protocol.yaml
[ -f "$SMOKE" ] || { echo "run t17_prepare.sh first (smoke_protocol.yaml)" >&2; exit 2; }
[ -f "$T18_OUT/pins.json" ] || { echo "run t18_prepare.sh first (pins.json)" >&2; exit 2; }
PROTO=(--protocol "$PROTOCOL")
S0=$T18_B0_RUNS/S0-smoke-B0; PA=$T18_B0_RUNS/pilot_a-B0-s$SEED
S1=S1-smoke-B1; PB=pilot_a-B1-s$SEED

read_protocol() {  # python expression over the loaded protocol `p`
  (t18_bundle_env; python - "$PROTOCOL" "$1" <<'PY'
import sys
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol
p = load_protocol(sys.argv[1]); print(eval(sys.argv[2]))
PY
  ) 2>/dev/null | tail -1
}
PA_STEPS=$(read_protocol 'p["phases"]["pilot_a"]["steps"]')
RATIO=$(read_protocol 'p["prototype_cost"]["strict_vs_fused_native"]["async_step_time"]')
[ -n "$PA_STEPS" ] && [ -n "$RATIO" ] || { echo "cannot read the protocol" >&2; exit 2; }

trusted() { grep -q '"verdict": "TRUSTED"' "$1/check.json" 2>/dev/null; }
train() {  # id max_minutes ref run_arm-args...
  local id=$1 max=$2 ref=$3; shift 3
  if [ -e "$T18_OUT/runs/$id" ]; then
    trusted "$T18_OUT/runs/$id" && { log "skip $id (trusted)"; return 0; }
    log "STOP: runs/$id exists but is not trusted; move it to not-green/ with a reason first"; exit 1
  fi
  local left; left=$(remaining_min "$J")
  [ "$left" -ge $(( max + 15 )) ] || { log "STOP: $id needs up to $max min, $left min left"; exit 3; }
  bash "$D/t18_run.sh" "$J" "$id" "$max" "$ref" "$@" </dev/null || { log "STOP: $id not trusted (runs/$id/check.json)"; exit 1; }
}
copy_base() {  # B0 run dir, B1 run id: the base model's (updates 0) results are the same for every arm
  local f b
  for f in "$1"/eval/*/step_00000.json; do
    [ -f "$f" ] || continue
    b=$(basename "$(dirname "$f")"); mkdir -p "$T18_OUT/runs/$2/eval/$b"
    cp -n "$f" "$T18_OUT/runs/$2/eval/$b/"
  done
}

log "t18_queue start: seed $SEED stages=$STAGES protocol=$(basename "$PROTOCOL") B0 runs=$(basename "$T18_B0_RUNS")"
for stage in $STAGES; do
  case $stage in
    S1)  # task 17's S0 settings with B1: 3 short updates, a checkpoint after each, tiny eval, report.
      ref=-; trusted "$S0" && ref=$S0
      [ "$ref" = - ] && log "S1: no trusted S0-smoke-B0; B1 is matched against B0's plan"
      train "$S1" 75 "$ref" --phase pilot_a --seed 1 "${PROTO[@]}" --steps 3 \
        --set max_new_tokens=1024 --set n_samples=4 --set batch_size=16 --set checkpoint_every=1
      base=(--base); [ "$ref" != - ] && [ -n "$(ls "$S0"/eval/*/step_00000.json 2>/dev/null)" ] && { copy_base "$S0" "$S1"; base=(); }
      bash "$D/t18_eval.sh" "$J" "$S1" "${base[@]}" --protocol "$SMOKE"
      n=$(find "$T18_OUT/runs/$S1/eval" -name 'step_*.json' | wc -l)
      [ "$n" = 12 ] || { log "STOP: S1 eval has $n of 12 files (3 benchmarks x base + 3 checkpoints)"; exit 1; }
      runs=("$T18_OUT/runs/$S1"); [ "$ref" != - ] && runs=("$S0" "${runs[@]}")
      (t18_bundle_env; python -m "$T17_PKG.pilot_a_report" --runs "${runs[@]}" --protocol "$SMOKE" \
        --out "$T18_OUT/reports/smoke") >> "$T18_OUT/t18.log" 2>&1 || { log "STOP: S1 report failed"; exit 1; }
      log "S1 OK: report in reports/smoke"
      ;;
    PB)
      ref=$PA
      if ! trusted "$PA"; then
        [ "${T18_ALLOW_PLAN_REFERENCE:-0}" = 1 ] || { log "STOP: pilot_a-B0-s$SEED is not TRUSTED in $(basename "$T18_B0_RUNS"); run task 17 PA (seed 1) or t18_b0.sh (other seeds) first (or set T18_ALLOW_PLAN_REFERENCE=1 on the owner's word)"; exit 1; }
        ref=-
      fi
      b0rec=$PA/run_record.json; [ -f "$b0rec" ] || b0rec=$T18_B0_RUNS/C0-calibration-B0-s1/run_record.json
      need=$(python3 "$D/t18_project.py" from-b0 "$b0rec" "$PA_STEPS" "$T18_PB_LIMIT_RATIO") || { log "STOP: no B0 record to project from (task 17 PA or C0)"; exit 1; }
      left=$(remaining_min "$J")
      log "pilot_a B1: limit $need min (B0 x $T18_PB_LIMIT_RATIO; protocol estimate x $RATIO), plus ~90 min evaluation; $left min left"
      [ "$left" -ge $(( need + 105 )) ] || { log "STOP: pilot_a B1 does not fit; report the projection to the owner"; exit 3; }
      train "$PB" "$need" "$ref" --phase pilot_a --seed "$SEED" "${PROTO[@]}"
      ;;
    EB)
      copy_base "$PA" "$PB"
      base=(); [ -n "$(ls "$T18_OUT/runs/$PB"/eval/*/step_00000.json 2>/dev/null)" ] || base=(--base)
      bash "$D/t18_eval.sh" "$J" "$PB" "${base[@]}" "${PROTO[@]}"
      n=$(find "$T18_OUT/runs/$PB/eval" -name 'step_*.json' | wc -l)
      log "EB: $n eval files (expected 93 = 3 benchmarks x (base + 30 checkpoints))"
      ;;
    R)
      n0=$(find "$PA/eval" -name 'step_*.json' 2>/dev/null | wc -l)
      [ "$n0" = 93 ] || log "R: B0 has $n0 of 93 eval files (task 17 EA); the report marks missing points"
      (t18_bundle_env; python -m "$T17_PKG.pilot_a_report" --runs "$PA" "$T18_OUT/runs/$PB" "${PROTO[@]}" \
        --out "$T18_OUT/reports/pilot_a") >> "$T18_OUT/t18.log" 2>&1 || { log "STOP: report failed"; exit 1; }
      log "report: reports/pilot_a/PILOT_A.md"
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
done
log "t18_queue done: seed $SEED stages=$STAGES"
