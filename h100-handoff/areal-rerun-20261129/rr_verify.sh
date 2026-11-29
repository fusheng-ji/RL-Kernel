#!/usr/bin/env bash
# Driver of one run: `verify run` from the run's output directory, with one RL-Kernel tree on PYTHONPATH.
# Like attempt 3's areal_run_verify.sh, but the mode comes from the arguments and the tree is explicit.
# usage: rr_verify.sh TREE HEAD_IP RUN_DIR <verify run args, e.g. --mode sync --arms native --steps 10>
set -uo pipefail
TREE=${1:?tree}; HEAD_IP=${2:?head ip}; RUN_DIR=${3:?run dir}; shift 3
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
export PYTHONPATH="$TREE${PYTHONPATH:+:$PYTHONPATH}"
export RLK_AREAL_WORKERS_READY_TIMEOUT="${RLK_AREAL_WORKERS_READY_TIMEOUT:-300}"
export RLK_AREAL_RAY_ROLE_RESOURCES=actor=rlk_actor_node
# Passed through to the RL-Kernel arm by launch.py in the round 1 tree; the before tree ignores it.
export FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="$RR_FA4_CACHE"
export RAY_ADDRESS="$HEAD_IP:$RR_RAY_PORT"
ray status >/dev/null || { echo "ray cluster not reachable" >&2; exit 1; }
mkdir -p "$RUN_DIR"
cd "$RUN_DIR" || exit 1
python -c 'import rl_engine, sys; print("driver rl_engine:", rl_engine.__file__)' > "$RUN_DIR/driver-import.txt" 2>&1
start=$SECONDS
python -m rl_engine.integrations.orchestrators.areal.verify run \
  --areal-root "$AREAL_ROOT" --model "$MODEL" --out "$RUN_DIR" \
  --scheduler ray --nodes 2 --gpus 4 --dataset-path "$GSM8K_PATH" \
  --vllm-execution graph "$@"
code=$?
echo "verify run exit=$code seconds=$((SECONDS - start)) args=$*" | tee -a "$RUN_DIR/../verify-status.txt"
exit $code
