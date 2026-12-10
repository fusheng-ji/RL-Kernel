#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
# INK-43..53 / INK-23 / INK-34 / INK-71 stages inside the Miles image on one GPU.
#   sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out \
#     --export=ALL,WORK=<WORK>,W=<W>,THIS=<THIS_DIR>,TAG=<TAG>,ARITH=<v1|v2|v3> run_image_1gpu.sbatch A0 A1 A2 A3 A4 A5 A6 A7
# WORK holds images/miles-inkling2-mini.sqsh and models/Inkling-2-Mini-bf16; outputs go to
# $WORK/ink56-abl-$TAG-$ARITH/.
# Optional GPU=<k>: pin card k (CUDA_VISIBLE_DEVICES=<k> inside the container) when the
# allocation has more than one GPU.
: "${WORK:?}" "${W:?}" "${THIS:?}" "${TAG:?}" "${ARITH:?}"
# A worktree's .git points into the clone's git directory: mount that too.
GITDIR=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir) || exit 2
MOUNTS="$WORK:$WORK,$W:$W,$THIS:$THIS,$GITDIR:$GITDIR"
# If the checkpoint folder is a symlink out of WORK, mount its target at the same path as well.
CKPT_REAL=$(readlink -f "$WORK/models/Inkling-2-Mini-bf16") || exit 2
case $CKPT_REAL in "$WORK"/*) ;; *) MOUNTS="$MOUNTS,$CKPT_REAL:$CKPT_REAL" ;; esac
PIN=""
if [ -n "${GPU:-}" ]; then PIN="export CUDA_VISIBLE_DEVICES=$GPU;"; fi
srun --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root \
     --no-container-mount-home --container-writable \
     --container-mounts="$MOUNTS" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root; $PIN \
       W=$W PY=python3 WORK=$WORK TAG=$TAG ARITH=$ARITH EXPECTED_CAP=\${EXPECTED_CAP:-9.0} \
       bash $THIS/scripts/run_stage.sh $*"
echo "rc=$?"
