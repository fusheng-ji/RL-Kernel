#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# One GPU inside the miles image.  usage:
#   sbatch --export=ALL,WORK=<WORK>,REPO=<REPO>,TAG=<tag>[,BUILD_C=1][,SGL=<file>] [--time=..] \
#          run_1gpu.sbatch m0_env|m1_tests|m2_determinism|m3_bench
# Optional: IMAGE (default <WORK>/images/miles-inkling2-mini.sqsh).
set -u
: "${WORK:?}" "${REPO:?}" "${TAG:?}"
STAGE=$1
IMAGE=${IMAGE:-$WORK/images/miles-inkling2-mini.sqsh}
THIS=$REPO/h100-handoff/ink56-moe-kernels
srun --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
     --container-mounts="$WORK:$WORK,$REPO:$REPO" --container-workdir=/root \
     bash -c "export WORK=$WORK REPO=$REPO TAG=$TAG SGL=${SGL:-} BUILD_C=${BUILD_C:-0} \
              CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-0}; \
              bash $THIS/scripts/run_stage_in_container.sh $STAGE"
rc=$?
echo "stage $STAGE rc=$rc"
exit $rc
