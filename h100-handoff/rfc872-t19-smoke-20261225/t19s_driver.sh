#!/usr/bin/env bash
# Driver of one arm: import check, then run_arm with the pins.
# usage: t19s_driver.sh HEAD_IP ARM
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19s_env.sh"
HEAD_IP=${1:?head ip}; ARM=${2:?arm}
t19s_bundle_env
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1 HF_HUB_OFFLINE=1
export RLK_AREAL_WORKERS_READY_TIMEOUT="${RLK_AREAL_WORKERS_READY_TIMEOUT:-300}"
export RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node
export RAY_ADDRESS="$HEAD_IP:$T19S_RAY_PORT"
ray status >/dev/null || { echo "ray cluster not reachable" >&2; exit 1; }
R=$T19S_OUT/runs/$ARM
cd "$R" || exit 1
python "$D/t19s_imports.py" "$(cat "$T19S_TREE/RLK_TREE_ID")" "$R/driver-imports.json" \
  || { echo "driver imports are not the pinned ones"; exit 1; }
t19s_arm_args "$ARM"
start=$SECONDS
python -m "$T19S_PKG.run_arm" "${T19S_ARGS[@]}" --run-id "$ARM" --out "$T19S_OUT/runs"
code=$?
echo "run_arm exit=$code seconds=$((SECONDS - start)) arm=$ARM" | tee -a "$R/driver-status.txt"
exit $code
