#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
# Several stages in one step of the Miles image, one GPU each (no --overlap). Give the GPU count and
# the site's partition/account/time on the sbatch line, e.g.
#   sbatch --gres=gpu:4 --export=ALL,W=<W>,WORK=<WORK>,TAG=<tag> run_parallel.sbatch S0+S1:0 S2:1 S3:2
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
THIS=$W/h100-handoff/ink56-sglang-binding
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$W:$W" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
              W=$W WORK=$WORK THIS=$THIS TAG=$TAG CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-}; bash $THIS/scripts/run_parallel.sh $*"
rc=$?
echo "parallel rc=$rc"
exit $rc
