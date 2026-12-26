#!/usr/bin/env bash
# Pilot b (RFC #872 task 19): B2, 300 updates, step by step. README.md says what each step needs.
# usage (login shell): bash t19b.sh build|prepare JOB
#                      bash t19b.sh queue JOB            (detached, see README)
#                      bash t19b.sh summary
#                      bash t19b.sh collect JOB[,JOB] HOST_A,HOST_B[,...]
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19b_env.sh"
stop() { echo "PILOT B STOP: $1" >&2; exit "${2:-1}"; }
mkdir -p "$T19B_OUT"; cd "$T19B_OUT" || stop "cd T19B_OUT"   # not in some other RL-Kernel checkout
R=$T19B_OUT/runs/$T19B_ID

summary() {  # also the failed launches set aside in not-green/: the protocol reports every one
  local d others=()
  for d in "$T19B_OUT"/not-green/*/; do [ -f "$d/run_record.json" ] && others+=("${d%/}"); done
  (t19s_bundle_env; python -m "$T19B_PKG.pilot_summary" --protocol "$T19B_PROTOCOL" --out "$T19B_OUT/summary" \
    --runs "$T19B_REF" "$T19B_OUT/reference/pilot_a-B1-s1" "$R" "${others[@]}") > "$T19B_OUT/summary.log" 2>&1 \
    || { log "summary failed (summary.log)"; return 1; }
  log "SUMMARY: summary/PILOT_SUMMARY.md"
}

not_trusted() {
  if [ -f "$R/start-failed.txt" ]; then
    log "QUEUE STOP: $T19B_ID was not launched ($(cat "$R/start-failed.txt")); see README, 'When the queue stops'"
  else
    log "QUEUE STOP: $T19B_ID is not TRUSTED; report it, do not repeat it"
  fi
  exit 4
}

STEP=${1:-}; [ $# -gt 0 ] && shift
case $STEP in
  build|prepare|queue) problem=$(t19b_gate_problem); [ -z "$problem" ] || stop "GATE: $problem" 3 ;;
esac
case $STEP in
  build)
    if tail -1 "$T19B_OUT/build/build-check.txt" 2>/dev/null | grep -q "BUILD OK" \
      && [ "$(cat "$T19B_TREE/RLK_TREE_ID" 2>/dev/null)" = "t19s $(git -C "$T19B_TREE" rev-parse --short=9 HEAD)" ]; then
      log "already built ($(cat "$T19B_TREE/RLK_TREE_ID")), not rebuilding"; exit 0
    fi
    bash "$SMOKE/t19s_build.sh" "${1:?job}" ;;
  prepare) bash "$D/t19b_prepare.sh" "${1:?job}" ;;
  queue)
    J=${1:?job}
    tail -1 "$T19B_OUT/prepare/prepare.log" 2>/dev/null | grep -q "PREPARE OK" || stop "run t19b.sh prepare first"
    if [ ! -e "$R" ]; then
      left=$(remaining_min "$J"); need=$(( T19B_LIMIT_MIN + 15 ))
      [ "$left" -ge "$need" ] || { log "QUEUE STOP: the run needs $need min, $left left"; exit 3; }
      bash "$D/t19b_run.sh" "$J" || not_trusted
    fi
    grep -q '"verdict": "TRUSTED"' "$R/check.json" 2>/dev/null || not_trusted
    if [ ! -e "$R/EVAL_OK" ]; then
      left=$(remaining_min "$J")
      [ "$left" -ge "$T19B_EVAL_MIN" ] || { log "QUEUE STOP: the evaluation needs $T19B_EVAL_MIN min, $left left: next allocation"; exit 3; }
      bash "$D/t19b_eval.sh" "$J" || { log "QUEUE STOP: evaluation incomplete (eval-logs/); the same command resumes it"; exit 4; }
      touch "$R/EVAL_OK"
    fi
    summary || exit 4
    log "QUEUE DONE" ;;
  summary) summary ;;
  collect)
    python3 "$D/t19b_collect.py" --out "$T19B_OUT/results" --jobs "${1:?job[,job]}" --hosts "${2:?host-a,host-b[,...]}" ;;
  *) stop "unknown step '$STEP'" 2 ;;
esac
