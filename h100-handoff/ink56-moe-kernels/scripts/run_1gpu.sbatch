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
EXTRA=""
[ -n "${SGL:-}" ] && EXTRA="SGL=$SGL"
[ -n "${BUILD_C:-}" ] && EXTRA="$EXTRA BUILD_C=$BUILD_C"
mkdir -p "$WORK/runs/container-home-$TAG-$STAGE"
srun --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
     --container-mounts="$WORK:$WORK,$REPO:$REPO" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export W=$REPO WORK=$WORK TAG=$TAG PY=\$(command -v python3) $EXTRA \
              HOME=$WORK/runs/container-home-$TAG-$STAGE HF_HUB_OFFLINE=1 \
              GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'; \
              bash $THIS/scripts/$STAGE.sh"
rc=$?
rm -rf "$WORK/runs/container-home-$TAG-$STAGE"
echo "stage $STAGE rc=$rc"
exit $rc
