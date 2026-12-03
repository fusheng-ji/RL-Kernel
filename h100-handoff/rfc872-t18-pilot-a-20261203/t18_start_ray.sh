#!/usr/bin/env bash
# Start a Ray head or worker with the t18 tree first on PYTHONPATH (as t17_start_ray.sh for the t17 tree).
# usage: t18_start_ray.sh head | worker HEAD_IP      (RAY_NODE_RESOURCES comes from the caller)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t18_env.sh"
ROLE=${1:?head|worker}; shift
[ -f "$T18_TREE/RLK_TREE_ID" ] || { echo "t18_start_ray: run t18_build.sh first" >&2; exit 1; }
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH
export PYTHONPATH="$T18_TREE" RR_TREE="$T18_TREE"
exec bash "${T17_START_RAY:-$T17_BUNDLE_SCRIPTS/start_ray.sh}" "$ROLE" "$@"
