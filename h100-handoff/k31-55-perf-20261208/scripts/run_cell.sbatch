#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=400G
# SPDX-License-Identifier: Apache-2.0
# One row 55 cell on 1 x 4 or 2 x 4 H100, exclusive (both arms in this job). Add the site's
# partition/account/time and --nodes on the sbatch line.
# usage: sbatch --nodes=<1|2> --export=ALL,W=<W>,WORK=<WORK>,TAG=<tag>,CELL=<cell>,LAYERS=<4|13>,NODES=<1|2>,LOSS=<recipe|policy>[,IFNAME=<if>] run_cell.sbatch
# EXTRA_MOUNTS=src:dst[,...] only when <WORK> holds symlinks into another file system.
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}" "${CELL:?}" "${LAYERS:?}" "${NODES:?}" "${LOSS:?}"
THIS=$W/h100-handoff/k31-55-perf-20261208
IMAGE=$WORK/images/miles-kimi-k31.sqsh
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --ntasks=$NODES --ntasks-per-node=1 --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$W:$W${EXTRA_MOUNTS:+,$EXTRA_MOUNTS}" --container-workdir=/root \
     bash -c "git config --global --add safe.directory '*'; \
              W=$W WORK=$WORK TAG=$TAG CELL=$CELL LAYERS=$LAYERS NODES=$NODES LOSS=$LOSS IFNAME='${IFNAME:-}' \
              STEPS=${STEPS:-6} IDLE_MAX_MIB=${IDLE_MAX_MIB:-1024} EXPECT_CC=${EXPECT_CC:-9.0} SECRET_USER=$USER \
              bash $THIS/scripts/stage.sh"
rc=$?; echo "cell $CELL rc=$rc"; exit $rc
