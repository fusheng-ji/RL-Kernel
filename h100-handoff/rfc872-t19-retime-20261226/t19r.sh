#!/usr/bin/env bash
# The re-times of B0 and B1, and B1 without the cached GEMM (B1-nocache, reported only): the smoke
# package's scripts with pilot a's settings and 30 updates.
# usage (login shell, in tmux): bash t19r.sh build|prepare|queue JOB
#                               bash t19r.sh verdict
#                               bash t19r.sh collect JOB HOST_A,HOST_B
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
SMOKE=$(cd "$D/../rfc872-t19-smoke-20261225" && pwd)
SMOKE_COMMIT=e338e63896203b3f9d993567048b9dc868857c55
: "${T19R_SMOKE_OUT:?set T19R_SMOKE_OUT to the T19S_OUT of the finished smoke}"
: "${T19S_OUT:?set T19S_OUT to a new directory, not the one of the smoke}"
export T19S_BRANCH=handoff/h100-rfc872-t20-full-comparison-20261229
export T19S_ARMS="B0 B1 B1-nocache" T19S_SCALE=protocol T19S_UPDATES=30 T19S_CAP_MIN=75
export T19S_NEED_MIN=${T19S_NEED_MIN:-50}
export T19S_SNAP_UPDATES=2  # as in pilot a: no process snapshots once two updates are done
# shellcheck disable=SC1091
source "$SMOKE/t19s_env.sh"

stop() { echo "RE-TIME STOP: $*" >&2; exit 2; }
[ "$(realpath "$T19S_OUT")" != "$(realpath "$T19R_SMOKE_OUT")" ] || stop "T19S_OUT is the smoke's directory"

smoke_ok() {
  local arm
  for arm in B0 B1; do
    grep -q '"verdict": "TRUSTED"' "$T19R_SMOKE_OUT/runs/$arm/check.json" 2>/dev/null \
      || stop "the smoke's $arm is not TRUSTED"
  done
  git -C "$T19S_TREE" diff --quiet "$SMOKE_COMMIT" HEAD -- . ':!h100-handoff' \
    || stop "the code outside h100-handoff/ differs from the smoke's"
}

case ${1:-} in
  build) smoke_ok; bash "$SMOKE/t19s_build.sh" "${2:?job}" ;;
  prepare)
    smoke_ok; bash "$SMOKE/t19s_prepare.sh" "${2:?job}" || exit 1
    for arm in $T19S_ARMS; do
      python3 "$D/t19r_verdict.py" --spec "$T19S_OUT/prepare/dry/$arm" "$arm" || stop "$arm is not pilot a's configuration"
    done
    touch "$T19S_OUT/prepare/spec-ok" ;;
  queue)
    smoke_ok; [ -e "$T19S_OUT/prepare/spec-ok" ] || stop "run t19r.sh prepare first"
    bash "$SMOKE/t19s_queue.sh" "${2:?job}"
    python3 "$D/t19r_verdict.py" "$T19S_OUT"; rc=$?
    log "RE-TIME $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$T19S_OUT/retime.json")"; exit $rc ;;
  verdict) python3 "$D/t19r_verdict.py" "$T19S_OUT" ;;
  collect) python3 "$SMOKE/t19s_collect.py" --out "$T19S_OUT/results" --job "${2:?job}" --hosts "${3:?host-a,host-b}" ;;
  *) stop "unknown step '${1:-}'" ;;
esac
