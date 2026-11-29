#!/usr/bin/env bash
# Start a Ray head or worker with one RL-Kernel tree first on PYTHONPATH, so that every Ray-spawned
# process (AReaL actor and rollout workers, vLLM) imports that tree.
# usage: rr_start_ray.sh TREE head
#        rr_start_ray.sh TREE worker HEAD_IP
# Runs inside an srun step; RAY_NODE_RESOURCES comes from the caller.
set -uo pipefail
TREE=${1:?tree}; ROLE=${2:?head|worker}; shift 2
[ -f "$TREE/RLK_TREE_ID" ] || { echo "rr_start_ray: $TREE has no RLK_TREE_ID (run rr_build.sh)" >&2; exit 1; }
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH
export PYTHONPATH="$TREE" RR_TREE="$TREE"
# The bundle's start_ray.sh sources activate.sh and cluster_env.sh. README step 0 checks that neither
# puts another RL-Kernel tree before this one; if one does, RR_START_RAY points at a copy that
# prepends TREE again after sourcing. rr_probe.py checks the result on both nodes.
exec bash "${RR_START_RAY:-$RR_BUNDLE_SCRIPTS/start_ray.sh}" "$ROLE" "$@"
