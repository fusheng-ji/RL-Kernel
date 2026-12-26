#!/usr/bin/env bash
# Start a Ray head or worker with this package's RL-Kernel tree and AReaL checkout first on
# PYTHONPATH. Runs inside an srun step; RAY_NODE_RESOURCES comes from the caller.
# usage: t19s_start_ray.sh head | worker HEAD_IP
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19s_env.sh"
ROLE=${1:?head|worker}; shift
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH
export PYTHONPATH="$T19S_TREE:$T19S_AREAL" RR_TREE="$T19S_TREE"
# The bundle's start_ray.sh, as in pilot a. If it puts another AReaL first, the probe stops the run:
# point T19S_START_RAY at a copy that restores PYTHONPATH after its `source` lines (README, step 0).
exec bash "${T19S_START_RAY:-$T17_BUNDLE_SCRIPTS/start_ray.sh}" "$ROLE" "$@"
