#!/usr/bin/env bash
# B0, B1, B2 one after another. B0 is the reference and uses the path all three share, so nothing
# runs after a B0 that is not TRUSTED. B1 and B2 do not depend on each other: both always run.
# usage (login shell, in tmux): bash t19s_queue.sh JOB [ARM ...]
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19s_env.sh"
J=${1:?job}; shift; ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || read -ra ARMS <<<"$T19S_ARMS"
NEED=${T19S_NEED_MIN:-30}; bad=0
for arm in "${ARMS[@]}"; do
  if [ "$arm" != B0 ] && ! grep -q '"verdict": "TRUSTED"' "$T19S_OUT/runs/B0/check.json" 2>/dev/null; then
    log "QUEUE STOP: B0 is not TRUSTED"; exit 1
  fi
  left=$(remaining_min "$J")
  [ "$left" -ge "$NEED" ] || { log "QUEUE STOP: $left min left, $arm needs $NEED"; exit 3; }
  max=$(( left - 5 < T19S_CAP_MIN ? left - 5 : T19S_CAP_MIN ))
  bash "$D/t19s_run.sh" "$J" "$arm" "$max" || bad=1
done
log "QUEUE DONE: $(for a in $T19S_ARMS; do printf '%s=%s ' "$a" "$(grep -oE 'NOT_TRUSTED|TRUSTED' "$T19S_OUT/runs/$a/check.json" 2>/dev/null | head -1)"; done)"
exit $bad
