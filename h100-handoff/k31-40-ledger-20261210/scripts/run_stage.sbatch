#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
# RFC #924 item 40 H100 handoff (row 54's harness): one stage in the Miles Kimi-K3.1 image, one task per node.
#
#   sbatch <site partition/account/cpu options> --nodes=1 --gres=gpu:1 --time=00:45:00 \
#     --export=ALL,W=<W>,WORK=<WORK>,STAGE=f0,TAG=r1 <W>/h100-handoff/k31-40-ledger-20261210/scripts/run_stage.sbatch
#   sbatch <site options> --nodes=1 --gres=gpu:4 --time=<cap> --export=ALL,W=<W>,WORK=<WORK>,STAGE=l4o,TAG=r1 <same>
#   sbatch <site options> --nodes=2 --gres=gpu:4 --time=<cap> --export=ALL,W=<W>,WORK=<WORK>,STAGE=s3n2,TAG=r1,IFNAME=<if> <same>
set -u
: "${W:?}" "${WORK:?}" "${STAGE:?}" "${TAG:?}"
srun --ntasks-per-node=1 --container-image="$WORK/images/miles-kimi-k31.sqsh" --container-remap-root \
     --no-container-mount-home --container-writable --container-mounts="$WORK:$WORK,$W:$W" --container-workdir=/root \
     bash -c "W='$W' WORK='$WORK' TAG='$TAG' IFNAME='${IFNAME:-}' GPUS_PER_NODE='${GPUS_PER_NODE:-4}' \
              HARDWARE='${HARDWARE:-H100}' MEMFRAC13='${MEMFRAC13:-0.85}' CELL_TIMEOUT='${CELL_TIMEOUT:-10800}' \
              K31_54_IDLE_MAX_GIB='${K31_54_IDLE_MAX_GIB:-1.0}' \
              bash '$W/h100-handoff/k31-40-ledger-20261210/scripts/stage.sh' '$STAGE'"
rc=$?
echo "stage rc=$rc"
exit $rc
