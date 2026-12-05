#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:30:00
# INK-56 ops kernel stages inside the Miles image on ONE pinned GPU of a multi-GPU allocation.
#   sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out \
#     --export=ALL,WORK=<WORK>,W=<W>,THIS=<THIS_DIR>,TAG=<TAG>,PIN=<k> run_image_pinned.sbatch K0 K1 K2 K3 K4 K5 K6
# The image step sees every GPU of the allocation; the stages use only GPU <k> (nvidia-smi index).
# Inside an existing image step on a 1x4 / 2x4 node, run the inner command below directly with
# CUDA_VISIBLE_DEVICES=<k>; several runbooks may run in parallel on different k. No --overlap.
: "${WORK:?}" "${W:?}" "${THIS:?}" "${TAG:?}" "${PIN:?}"
GITDIR=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir) || exit 2
srun --ntasks=1 --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root \
     --no-container-mount-home --container-writable \
     --container-mounts="$WORK:$WORK,$W:$W,$THIS:$THIS,$GITDIR:$GITDIR" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root; nvidia-smi -L | sed 's/(UUID.*//'; \
       CUDA_VISIBLE_DEVICES=$PIN W=$W PY=python3 WORK=$WORK TAG=$TAG EXPECTED_CAP=\${EXPECTED_CAP:-9.0} \
       bash $THIS/scripts/run_ops.sh $*"
echo "rc=$?"
