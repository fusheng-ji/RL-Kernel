#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=800G
#SBATCH --exclusive
# SPDX-License-Identifier: Apache-2.0
# Two nodes of four H100 inside the Miles Kimi-K3.1 image (enroot/pyxis), one task per node.
# Add the site's partition/account/time on the sbatch line.
# usage: sbatch --export=ALL,W=<W>,WORK=<WORK>,TAG=<tag>[,LOGPROB_CHUNK=...][,IFNAME=...] run_2x4.sbatch
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
THIS=$W/h100-handoff/k31-40-g08n2-20261213
IMAGE=${IMAGE:-$WORK/images/miles-kimi-k31.sqsh}
# a launcher step may leave its own CPU and memory limits in the environment; srun would apply them to this step
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --nodes=2 --ntasks-per-node=1 --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$W:$W" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1; \
              git config --global --add safe.directory '*'; \
              W=$W WORK=$WORK TAG=$TAG MEMFRAC=${MEMFRAC:-0.96} KV_TOKENS=${KV_TOKENS:-32768} LOGPROB_CHUNK=${LOGPROB_CHUNK:-256} SGLANG_EXTRA='${SGLANG_EXTRA:-}' \
              IFNAME=${IFNAME:-} IDLE_MAX_MIB=${IDLE_MAX_MIB:-1024} \
              bash $THIS/scripts/stage.sh"
rc=$?
echo "stage rc=$rc"
exit $rc
