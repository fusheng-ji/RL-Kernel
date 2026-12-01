#!/usr/bin/env bash
# Start a Ray head or worker with the t17 tree first on PYTHONPATH, so every Ray-spawned process
# (AReaL actor and rollout workers, vLLM) imports it. Runs inside an srun step.
# usage: t17_start_ray.sh head | worker HEAD_IP      (RAY_NODE_RESOURCES comes from the caller)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t17_env.sh"
ROLE=${1:?head|worker}; shift
[ -f "$T17_TREE/RLK_TREE_ID" ] || { echo "t17_start_ray: run t17_build.sh first" >&2; exit 1; }
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH
export PYTHONPATH="$T17_TREE" RR_TREE="$T17_TREE"
# Same bundle start_ray.sh as the joint re-run; README step 0 checks it does not put another
# RL-Kernel tree first. t17_probe.py checks the result on both nodes.
exec bash "${T17_START_RAY:-$T17_BUNDLE_SCRIPTS/start_ray.sh}" "$ROLE" "$@"
