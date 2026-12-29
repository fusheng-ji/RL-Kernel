#!/usr/bin/env bash
# Driver of one attempt (inside the job, node-a): import check, then `full_comparison launch` =
# matched preflight against the seed's B0, run_arm, consistency gate, matched check, manifest.
# usage: t20_driver.sh HEAD_IP ROOT RUN_ID [run_arm arguments, e.g. the smoke's settings]
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t20_env.sh"
HEAD_IP=${1:?head ip}; ROOT=${2:?root}; ID=${3:?run id}; shift 3
t19s_bundle_env
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1 HF_HUB_OFFLINE=1
export RLK_AREAL_WORKERS_READY_TIMEOUT="${RLK_AREAL_WORKERS_READY_TIMEOUT:-300}"
export RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node
export RAY_ADDRESS="$HEAD_IP:$T19S_RAY_PORT"
ray status >/dev/null || { echo "ray cluster not reachable" >&2; exit 1; }
R=$ROOT/runs/$ID
cd "$R" || exit 1
python "$SMOKE/t19s_imports.py" "$(cat "$T20_TREE/RLK_TREE_ID")" "$R/driver-imports.json" \
  || { echo "driver imports are not the pinned ones"; exit 1; }
t20_run_args
start=$SECONDS
python -m "$T20_FC" launch --root "$ROOT" --protocol "$T20_PROTOCOL" --run-id "$ID" -- "${T20_ARGS[@]}" "$@"
code=$?
echo "launch exit=$code seconds=$((SECONDS - start)) args=$*" | tee -a "$R/driver-status.txt"
exit $code
