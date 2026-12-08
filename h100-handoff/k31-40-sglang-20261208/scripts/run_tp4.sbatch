#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=400G
# SPDX-License-Identifier: Apache-2.0
# Four H100 of one node inside the Miles Kimi-K3.1 image (enroot/pyxis). Add the site's
# partition/account/time on the sbatch line.
# usage: sbatch --export=ALL,W=<W>,WORK=<WORK>,TAG=<tag>[,SGLANG_EXTRA=...] run_tp4.sbatch
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
THIS=$W/h100-handoff/k31-40-sglang-20261208
IMAGE=${IMAGE:-$WORK/images/miles-kimi-k31.sqsh}
# a launcher step may leave its own CPU and memory limits in the environment; srun would apply them to this step
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$W:$W" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1; \
              git config --global --add safe.directory '*'; \
              W=$W WORK=$WORK TAG=$TAG SGLANG_EXTRA='${SGLANG_EXTRA:-}' IDLE_MAX_MIB=${IDLE_MAX_MIB:-1024} \
              bash $THIS/scripts/stage.sh"
rc=$?
echo "stage rc=$rc"
exit $rc
