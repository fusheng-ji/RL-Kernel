#!/usr/bin/env bash
# The full comparison (RFC #872 task 20), step by step. README.md says what each step needs.
# usage (login shell): bash t20.sh build JOB
#                      bash t20.sh prepare JOB
#                      bash t20.sh queue JOB [S] [Q] [R]      (detached, see README)
#                      bash t20.sh owner status | requeue ... | retain ... | finish ...
#                      bash t20.sh collect JOB[,JOB] HOST_A,HOST_B[,...]
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t20_env.sh"
stop() { echo "T20 STOP: $1" >&2; exit "${2:-1}"; }
mkdir -p "$T20_OUT"; cd "$T20_OUT" || stop "cd T20_OUT"   # not in some other RL-Kernel checkout
STEP=${1:-}; [ $# -gt 0 ] && shift
case $STEP in
  build|prepare|queue)
    problem=$(t20_tree_problem); [ -z "$problem" ] || stop "NOT PINNED: $problem" 3 ;;
esac
case $STEP in
  build)
    # One build for the whole comparison: every run must have the same _C.
    if tail -1 "$T20_OUT/build/build-check.txt" 2>/dev/null | grep -q "BUILD OK" \
      && [ "$(cat "$T20_TREE/RLK_TREE_ID" 2>/dev/null)" = "t19s $(git -C "$T20_TREE" rev-parse --short=9 HEAD)" ]; then
      log "already built ($(cat "$T20_TREE/RLK_TREE_ID")), not rebuilding"; exit 0
    fi
    [ ! -e "$T20_OUT/pins.json" ] || stop "pins.json exists but the build is not this tree's: use a new T20_OUT"
    bash "$SMOKE/t19s_build.sh" "${1:?job}" ;;
  prepare) bash "$D/t20_prepare.sh" "${1:?job}" ;;
  queue) bash "$D/t20_queue.sh" "$@" ;;
  owner)
    case ${1:-} in status|requeue|retain|finish) ;; *) stop "owner status|requeue|retain|finish" 2 ;; esac
    full "${T20_ROOT:-$T20_OUT}" "$@" ;;
  collect)
    python3 "$D/t20_collect.py" --out "$T20_OUT/results" --jobs "${1:?job[,job]}" --hosts "${2:?host-a,host-b[,...]}" ;;
  *) stop "unknown step '$STEP'" 2 ;;
esac
