#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
# One H100 (M0, M1). Partition, account, time and --output are given on the sbatch line.
# usage: sbatch --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=<tag> [--time=..] run_1gpu.sbatch <stage script> [args...]
set -u
: "${WORK:?}" "${THIS:?}" "${RLK:?}" "${TAG:?}"
STAGE=$1; shift
export RUN=$WORK/ink56/runs/$(basename "$STAGE" .sh)-$TAG
mkdir -p "$RUN"
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$THIS:$THIS,$RLK:$RLK" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_OFFLINE=1 \
              WORK=$WORK THIS=$THIS RLK=$RLK RUN=$RUN TMPDIR=$RUN/tmp TRITON_CACHE_DIR=$RUN/triton; mkdir -p $RUN/tmp; \
              nvidia-smi > $RUN/nvidia-smi.txt 2>&1; bash $STAGE $*"
rc=$?
echo "stage rc=$rc"
exit $rc
