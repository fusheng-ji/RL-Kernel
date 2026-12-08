#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
# RFC #924 item 39 H100 handoff: one stage in the Miles Kimi-K3.1 image.
#
#   sbatch <site partition/account/time/cpu options> --gres=gpu:1 \
#     --export=ALL,W=<W>,WORK=<WORK>,STAGE=g1,TAG=r1 <W>/h100-handoff/k31-39-miles-megatron-20261208/scripts/run_stage.sbatch
#   sbatch <site options> --gres=gpu:4 --export=ALL,W=<W>,WORK=<WORK>,STAGE=g2,TAG=r1 <same script>
set -u
: "${W:?}" "${WORK:?}" "${STAGE:?}" "${TAG:?}"
srun --container-image="$WORK/images/miles-kimi-k31.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$W:$W" --container-workdir=/root \
     bash -c "W='$W' WORK='$WORK' TAG='$TAG' GPUS='${GPUS:-}' \
              bash '$W/h100-handoff/k31-39-miles-megatron-20261208/scripts/stage.sh' '$STAGE'"
rc=$?
echo "stage rc=$rc"
exit $rc
