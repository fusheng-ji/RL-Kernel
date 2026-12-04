#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
# One H100 inside the Miles image (enroot/pyxis). Add the site's partition/account/time on the sbatch line.
# usage: sbatch --export=ALL,W=<W>,WORK=<WORK>,TAG=<tag> run_stage_1gpu.sbatch S0|S1|S2|S3
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
STAGE=$1
THIS=$W/h100-handoff/ink56-sglang-binding
# a launcher step may leave its own CPU and memory limits in the environment; srun would apply them to this step
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$W:$W" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
              W=$W WORK=$WORK THIS=$THIS TAG=$TAG INK_PORT=$((30000 + RANDOM % 2000)); bash $THIS/scripts/stage.sh $STAGE"
rc=$?
echo "stage rc=$rc"
exit $rc
