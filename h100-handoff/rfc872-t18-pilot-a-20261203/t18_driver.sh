#!/usr/bin/env bash
# Driver of one B1 run: pilot_a (matched preflight against B0 -> run_arm -> gate and matched check),
# with the t18 tree first on PYTHONPATH, task 17's model and data, and the t18 pins.
# usage: t18_driver.sh HEAD_IP RUN_ID REFERENCE_RUN_DIR|- <run_arm args, e.g. --steps 3>
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t18_env.sh"
HEAD_IP=${1:?head ip}; ID=${2:?run id}; REF=${3:?reference run dir or -}; shift 3
t18_bundle_env
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1
export RLK_AREAL_WORKERS_READY_TIMEOUT="${RLK_AREAL_WORKERS_READY_TIMEOUT:-300}"
export RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node
export RAY_ADDRESS="$HEAD_IP:$T18_RAY_PORT"
export HF_HUB_OFFLINE=1
ray status >/dev/null || { echo "ray cluster not reachable" >&2; exit 1; }
R=$T18_OUT/runs/$ID
cd "$R" || exit 1
python -c 'import rl_engine, sys; print("driver rl_engine:", rl_engine.__file__)' > "$R/driver-import.txt" 2>&1
ref=(); [ "$REF" = - ] || ref=(--reference "$REF" --reference-tree "$T17_TREE")
allow=(); for k in "${T18_ALLOWED_REVISION_KEYS[@]}"; do allow+=(--allow-revision-key "$k"); done
start=$SECONDS
python -m "$T17_PKG.pilot_a" --arm B1 --run-id "$ID" --out "$T18_OUT/runs" "${ref[@]}" "${allow[@]}" -- \
  --model "$T17_MODEL" --data "$T17_DATA" --areal-root "$T17_AREAL_ROOT" --pins "$T18_OUT/pins.json" "$@"
code=$?
echo "pilot_a exit=$code seconds=$((SECONDS - start)) ref=$REF args=$*" | tee -a "$R/driver-status.txt"
exit $code
