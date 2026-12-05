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
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$THIS:$THIS,$RLK:$RLK" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
              WORK=$WORK THIS=$THIS RLK=$RLK RUN=$RUN TMPDIR=/tmp TRITON_CACHE_DIR=$RUN/triton; \
              bash $THIS/scripts/gpu_idle_check.sh $RUN/gpu_check_node0 || exit 96; \
              nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 5 > $RUN/gpu_mem_node0.csv 2>/dev/null & \
              bash $STAGE $*"
rc=$?
echo "stage rc=$rc"
exit $rc
