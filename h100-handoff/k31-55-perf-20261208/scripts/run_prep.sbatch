#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
# SPDX-License-Identifier: Apache-2.0
# Stage P0 (1 H100). Add the site's partition/account/time on the sbatch line.
# usage: sbatch --export=ALL,W=<W>,WORK=<WORK>[,LAYERS="4 13"] run_prep.sbatch
set -u
: "${W:?}" "${WORK:?}"
THIS=$W/h100-handoff/k31-55-perf-20261208
IMAGE=$WORK/images/miles-kimi-k31.sqsh
[ -f $IMAGE.sha256 ] || sha256sum $IMAGE | cut -d' ' -f1 > $IMAGE.sha256
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$W:$W${EXTRA_MOUNTS:+,$EXTRA_MOUNTS}" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY; export HOME=/root; git config --global --add safe.directory '*'; \
              W=$W WORK=$WORK LAYERS='${LAYERS:-4 13}' bash $THIS/scripts/prep.sh"
rc=$?; echo "P0 rc=$rc"; exit $rc
