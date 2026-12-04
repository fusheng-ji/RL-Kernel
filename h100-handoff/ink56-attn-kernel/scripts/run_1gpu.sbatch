#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# One GPU inside the miles image. usage:
#   sbatch --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,REPO=<REPO>,TAG=<tag> [--time=..] run_1gpu.sbatch <stage script>
# Optional: IMAGE (default <WORK>/images/miles-inkling2-mini.sqsh), EXPECT_CC (default 9.0).
set -u
: "${WORK:?}" "${THIS:?}" "${REPO:?}" "${TAG:?}"
STAGE=$1; shift
IMAGE=${IMAGE:-$WORK/images/miles-inkling2-mini.sqsh}
EXPECT_CC=${EXPECT_CC:-9.0}
RUN=$WORK/runs/ink56-attn/$(basename "$STAGE" .sh)-$TAG
if [ -e "$RUN" ]; then echo "run dir exists, rerun with a new TAG: $RUN"; exit 97; fi
mkdir -p "$RUN"
# code identity, taken on the host (git inside the container would see a foreign owner)
{
  echo "head $(git -C "$REPO" rev-parse HEAD)"
  echo "tree $(git -C "$REPO" rev-parse 'HEAD^{tree}')"
  echo "status_porcelain_uno_begin"; git -C "$REPO" status --porcelain -uno; echo "status_porcelain_uno_end"
} > "$RUN/git.txt" 2>&1
srun --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
     --container-mounts="$WORK:$WORK,$THIS:$THIS,$REPO:$REPO" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export WORK=$WORK THIS=$THIS REPO=$REPO RUN=$RUN EXPECT_CC=$EXPECT_CC \
              HOME=$RUN/home TMPDIR=$RUN/tmp TRITON_CACHE_DIR=$RUN/triton-cache \
              TORCHINDUCTOR_CACHE_DIR=$RUN/inductor-cache XDG_CACHE_HOME=$RUN/xdg-cache \
              PYTHONPATH=$REPO HF_HUB_OFFLINE=1; mkdir -p $RUN/home $RUN/tmp; cd $REPO; bash $STAGE $*"
rc=$?
echo "stage rc=$rc"
exit $rc
