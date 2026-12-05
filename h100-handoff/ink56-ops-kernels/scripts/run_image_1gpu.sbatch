#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# INK-56 ops kernel stages inside the Miles image on one GPU.
#   sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out \
#     --export=ALL,WORK=<WORK>,W=<W>,THIS=<THIS_DIR>,TAG=<TAG> run_image_1gpu.sbatch K0 K1 K2 K3 K4 K5 K6
# WORK holds images/miles-inkling2-mini.sqsh; outputs go to $WORK/ink56-ops-$TAG/.
: "${WORK:?}" "${W:?}" "${THIS:?}" "${TAG:?}"
# A worktree's .git points into the clone's git directory: mount that too.
GITDIR=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir) || exit 2
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root \
     --no-container-mount-home --container-writable \
     --container-mounts="$WORK:$WORK,$W:$W,$THIS:$THIS,$GITDIR:$GITDIR" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root; \
       W=$W PY=python3 WORK=$WORK TAG=$TAG EXPECTED_CAP=\${EXPECTED_CAP:-9.0} \
       bash $THIS/scripts/run_ops.sh $*"
echo "rc=$?"
