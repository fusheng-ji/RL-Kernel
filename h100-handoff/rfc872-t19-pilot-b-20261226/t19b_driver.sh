#!/usr/bin/env bash
# Driver of B2 (inside the job, node-a): import check, then pilot_a.py = matched preflight against
# pilot a's B0, run_arm, observed mismatches, matched check.
# usage: t19b_driver.sh HEAD_IP
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19b_env.sh"
HEAD_IP=${1:?head ip}
t19s_bundle_env
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1 HF_HUB_OFFLINE=1
export RLK_AREAL_WORKERS_READY_TIMEOUT="${RLK_AREAL_WORKERS_READY_TIMEOUT:-300}"
export RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node
export RAY_ADDRESS="$HEAD_IP:$T19S_RAY_PORT"
ray status >/dev/null || { echo "ray cluster not reachable" >&2; exit 1; }
R=$T19B_OUT/runs/$T19B_ID
cd "$R" || exit 1
python "$SMOKE/t19s_imports.py" "$(cat "$T19B_TREE/RLK_TREE_ID")" "$R/driver-imports.json" \
  || { echo "driver imports are not the pinned ones"; exit 1; }
start=$SECONDS
t19b_launch "$T19B_OUT/runs"
code=$?
echo "launch exit=$code seconds=$((SECONDS - start))" | tee -a "$R/driver-status.txt"
exit $code
