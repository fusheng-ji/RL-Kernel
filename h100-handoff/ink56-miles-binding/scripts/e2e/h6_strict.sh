#!/bin/bash
# Strict arm of the native Miles H100 stage h6_run100.sh (handoff/h100-miles-inkling2-20261126): the native script itself,
# run with the native run_stage.sbatch / node_entry.sh / lib_train.sh / $WORK/h100.env, plus only the
# RL_KERNEL_INKLING2_* environment. The file name keeps the native h6_ prefix so node_entry.sh starts the same
# per-stage helpers. $THIS is the native handoff folder; <RLK> must sit inside <WORK> (mounted) and is found
# from this file's path.
RLK=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
READBACK=$RUN/readback
source "$RLK/h100-handoff/ink56-miles-binding/scripts/strict_env.sh" strict
{ env | grep -E "^RL_KERNEL_INKLING2_" | sort; echo "PYTHONPATH=$PYTHONPATH"; echo "rlk $(git -c safe.directory="$RLK" -C "$RLK" rev-parse HEAD 2>&1)"; } > "$RUN/strict_launch_env.txt"
exec bash "$THIS/scripts/h6_run100.sh" "$@"
