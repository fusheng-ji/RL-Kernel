#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH --mem=0
# Round 4, H2n: nccl_p2p_probe.py under each NCCL setting, same image, same two nodes, no miles, no Ray.
# usage: sbatch --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,TAG=<tag> --time=00:50:00 run_nccl_probe.sbatch
# Each variant is its own torchrun (fresh NCCL); a hang ends at PROBE_TIMEOUT (NCCL watchdog) or at the outer
# 300 s timeout. Logs: $WORK/runs/h2n_nccl-$TAG/<variant>/node<N>.log, verdicts in verdict.txt.
set -u
: "${WORK:?}" "${THIS:?}" "${TAG:?}"
export RUN=$WORK/runs/h2n_nccl-$TAG
mkdir -p "$RUN"
HEAD_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
MASTER_ADDR=$(getent ahostsv4 "$HEAD_HOST" | awk 'NR==1{print $1}')
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --ntasks-per-node=1 --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$THIS:$THIS" --container-workdir=/root \
     bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root WORK=$WORK THIS=$THIS RUN=$RUN MASTER_ADDR=$MASTER_ADDR TMPDIR=/tmp; \
              bash $THIS/scripts/nccl_probe_node.sh"
rc=$?
echo "stage rc=$rc"
cat "$RUN/verdict.txt" 2>/dev/null
exit $rc
