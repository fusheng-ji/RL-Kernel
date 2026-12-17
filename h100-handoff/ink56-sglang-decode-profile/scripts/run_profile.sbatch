#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
# One H100 inside the Miles image (enroot/pyxis). Add the site's partition/account/time on the sbatch line.
# usage: sbatch --export=ALL,W=<W>,WORK=<WORK>,TAG=<tag>[,CAPTURE=full][,NSYS_DIR=<dir>] run_profile.sbatch
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
THIS=$W/h100-handoff/ink56-sglang-decode-profile
MOUNTS="$WORK:$WORK,$W:$W"
if [ -n "${NSYS_DIR:-}" ]; then
  MOUNTS="$MOUNTS,$NSYS_DIR:/opt/host-nsys:ro"
  export NSYS=/opt/host-nsys/target-linux-x64/nsys
fi
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$MOUNTS" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
              W=$W WORK=$WORK THIS=$THIS TAG=$TAG CAPTURE=${CAPTURE:-window} NSYS=${NSYS:-nsys}; bash $THIS/scripts/profile.sh"
rc=$?
echo "profile job rc=$rc"
exit $rc
