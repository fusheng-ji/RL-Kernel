#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH --mem=0
# One node x 4 H100, no Ray (W3 launches sglang.launch_server itself). Partition, account, time, --output on the sbatch line.
# usage: sbatch --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=<tag> [--time=..] run_1node.sbatch <stage script>
set -u
: "${WORK:?}" "${THIS:?}" "${RLK:?}" "${TAG:?}"
STAGE=$1; shift
export RUN=$WORK/ink56-ws2/runs/$(basename "$STAGE" .sh)-$TAG
mkdir -p "$RUN"
# WS2_* knobs (WS2_ARMS, WS2_ARITH, WS2_TPS, ...) reach the container through a file in the run directory: an
# allocation shell or batch script may carry SLURM_EXPORT_ENV=NONE, and then srun passes no environment at all.
for v in $(compgen -e | grep -E '^WS2_'); do printf 'export %s=%q\n' "$v" "${!v}"; done > "$RUN/.ws2_vars.sh"
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$THIS:$THIS,$RLK:$RLK" --container-workdir=/root \
     bash -c ". $RUN/.ws2_vars.sh; unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
              WORK=$WORK THIS=$THIS RLK=$RLK RUN=$RUN TMPDIR=/tmp TRITON_CACHE_DIR=$RUN/triton; \
              bash $THIS/scripts/gpu_idle_check.sh $RUN/gpu_check_node0 || exit 96; \
              nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 5 > $RUN/gpu_mem_node0.csv 2>/dev/null & \
              bash $STAGE $*"
rc=$?
rm -f "$RUN/.ws2_vars.sh"
echo "stage rc=$rc"
exit $rc
