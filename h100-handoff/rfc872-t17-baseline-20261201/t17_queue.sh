#!/usr/bin/env bash
# The task 17 baseline under the task 16 protocol, in order:
#   S0 smoke -> C0 calibration (protocol budget_rules.calibration, time gate) ->
#   PA pilot_a B0 seed 1 (300 async) -> EA its evaluation ->
#   SC full_sync_control B0 seed 1 (150 sync) -> ES its evaluation -> R report.
# One run at a time, fresh Ray each. Stops at the first run that is not TRUSTED or when the next
# stage does not fit the allocation. Re-running skips TRUSTED runs and finished evaluation files.
# usage (login shell, in tmux): bash t17_queue.sh JOB [STAGE ...]   stages: S0 C0 PA EA SC ES R
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t17_env.sh"
J=${1:?job}; shift
STAGES=${*:-S0 C0 PA EA SC ES R}
PROTOCOL=${T17_PROTOCOL:-$T17_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml}
SMOKE=$T17_OUT/smoke_protocol.yaml
[ -f "$SMOKE" ] || { echo "run t17_prepare.sh first (smoke_protocol.yaml)" >&2; exit 2; }
PROTO=(--protocol "$PROTOCOL")
S0=S0-smoke-B0; C0=C0-calibration-B0-s1; PA=pilot_a-B0-s1; SC=full_sync_control-B0-s1

read_protocol() {  # python expression over the loaded protocol `p`
  (t17_bundle_env; python - "$PROTOCOL" "$1" <<'PY'
import sys
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol
p = load_protocol(sys.argv[1]); print(eval(sys.argv[2]))
PY
  ) 2>/dev/null | tail -1
}
CAL_STEPS=$(read_protocol 'p["budget_rules"]["calibration"]["steps"]')
CAL_MAX_H=$(read_protocol 'p["budget_rules"]["calibration"]["max_projected_hours"]')
PA_STEPS=$(read_protocol 'p["phases"]["pilot_a"]["steps"]')
SC_STEPS=$(read_protocol 'p["phases"]["full_sync_control"]["steps"]')
[ -n "$CAL_STEPS" ] && [ -n "$PA_STEPS" ] || { echo "cannot read the protocol" >&2; exit 2; }

trusted() { grep -q '"verdict": "TRUSTED"' "$T17_OUT/runs/$1/check.json" 2>/dev/null; }
train() {  # id max_minutes run_arm-args...
  local id=$1 max=$2; shift 2
  if [ -e "$T17_OUT/runs/$id" ]; then
    trusted "$id" && { log "skip $id (trusted)"; return 0; }
    log "STOP: runs/$id exists but is not trusted; move it to not-green/ with a reason first"; exit 1
  fi
  local left; left=$(remaining_min "$J")
  [ "$left" -ge $(( max + 15 )) ] || { log "STOP: $id needs up to $max min, $left min left"; exit 3; }
  bash "$D/t17_run.sh" "$J" "$id" "$max" "$@" </dev/null || { log "STOP: $id not trusted (runs/$id/check.json)"; exit 1; }
}
project() {  # minutes for N updates: start-up + N x steady C0 step (x factor) + saves (S0's save time)
  python3 - "$T17_OUT/runs/$C0/run_record.json" "$T17_OUT/runs/$S0/run_record.json" "$1" "$2" <<'PY'
import json, statistics, sys
c0, s0 = (json.load(open(p)) for p in sys.argv[1:3]); n = int(sys.argv[3]); factor = float(sys.argv[4])
steady = [s["duration_s"] - s["excluded_s"] for s in c0["steps"][1:]]
save = max((s["timeperf"].get("save", 0.0) for s in s0["steps"]), default=0.0)
minutes = (c0["startup_s"] + n * statistics.fmean(steady) * factor + (n // 10) * save) / 60
print(int(minutes * 1.15) + 1)  # 15 % margin
PY
}

log "t17_queue start: stages=$STAGES protocol=$(basename "$PROTOCOL")"
for stage in $STAGES; do
  case $stage in
    S0)  # 3 short updates, a checkpoint after each, tiny eval, capture and report: the whole path.
      train "$S0" 60 --arm B0 --phase pilot_a --seed 1 "${PROTO[@]}" --steps 3 \
        --set max_new_tokens=1024 --set n_samples=4 --set batch_size=16 --set checkpoint_every=1
      bash "$D/t17_eval.sh" "$J" "$S0" --base --protocol "$SMOKE"
      n=$(find "$T17_OUT/runs/$S0/eval" -name 'step_*.json' | wc -l)
      [ "$n" = 12 ] || { log "STOP: S0 eval wrote $n of 12 files (3 benchmarks x base + 3 checkpoints)"; exit 1; }
      (t17_bundle_env; python -m "$T17_PKG.report" --runs "$T17_OUT/runs/$S0" --protocol "$SMOKE" \
        --out "$T17_OUT/reports/smoke") >> "$T17_OUT/t17.log" 2>&1 || { log "STOP: S0 report failed"; exit 1; }
      log "S0 OK: report in reports/smoke"
      ;;
    C0)  # protocol budget_rules.calibration: B0, full settings, no checkpoints.
      train "$C0" 180 --arm B0 --phase pilot_a --seed 1 "${PROTO[@]}" --steps "$CAL_STEPS" \
        --set checkpoint_every=1000
      need=$(project "$PA_STEPS" 1.0)
      log "calibration: pilot_a projected at $need min for $PA_STEPS updates (protocol limit ${CAL_MAX_H} h)"
      [ "$need" -le $(( ${CAL_MAX_H%.*} * 60 )) ] || {
        log "STOP: projection over budget_rules.calibration.max_projected_hours; the protocol owner applies the fallback (new protocol version)"; exit 3; }
      ;;
    PA)
      need=$(project "$PA_STEPS" 1.0) || { log "STOP: no calibration (run C0 first)"; exit 1; }
      left=$(remaining_min "$J")
      log "pilot_a B0: projected $need min, plus ~90 min evaluation; $left min left"
      [ "$left" -ge $(( need + 105 )) ] || { log "STOP: pilot_a B0 does not fit; report C0 to the owner"; exit 3; }
      train "$PA" "$need" --arm B0 --phase pilot_a --seed 1 "${PROTO[@]}"
      ;;
    EA)
      bash "$D/t17_eval.sh" "$J" "$PA" --base "${PROTO[@]}"
      ;;
    SC)  # sync control, the protocol's full_sync_control phase for B0
      need=$(project "$SC_STEPS" 1.5) || { log "STOP: no calibration"; exit 1; }
      left=$(remaining_min "$J")
      [ "$left" -ge $(( need + 60 )) ] || { log "SKIP SC: needs ~$need + 60 min, $left min left"; continue; }
      train "$SC" "$need" --arm B0 --phase full_sync_control --seed 1 "${PROTO[@]}"
      ;;
    ES)
      [ -d "$T17_OUT/runs/$SC" ] || { log "skip ES (no SC run)"; continue; }
      # The base model is the same for every run: reuse pilot_a's updates-0 results.
      for f in "$T17_OUT/runs/$PA"/eval/*/step_00000.json; do
        [ -f "$f" ] || continue
        b=$(basename "$(dirname "$f")"); mkdir -p "$T17_OUT/runs/$SC/eval/$b"
        cp -n "$f" "$T17_OUT/runs/$SC/eval/$b/"
      done
      bash "$D/t17_eval.sh" "$J" "$SC" "${PROTO[@]}"
      ;;
    R)
      runs=(); for id in "$PA" "$SC"; do [ -d "$T17_OUT/runs/$id" ] && runs+=("$T17_OUT/runs/$id"); done
      (t17_bundle_env; python -m "$T17_PKG.report" --runs "${runs[@]}" "${PROTO[@]}" \
        --out "$T17_OUT/reports/baseline") >> "$T17_OUT/t17.log" 2>&1 || { log "STOP: report failed"; exit 1; }
      log "report: reports/baseline/REPORT.md"
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
done
log "t17_queue done: stages=$STAGES"
