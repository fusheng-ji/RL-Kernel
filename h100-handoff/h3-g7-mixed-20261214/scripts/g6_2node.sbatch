#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
# G6 on two nodes x 4 GPUs: one Ray cluster (head on the first node), the verl-omni driver on the head.
# usage: sbatch [--partition/--account/--time/--output] --gres=gpu:4 --exclusive --mem=0 \
#          --export=ALL,THIS_DIR=<this scripts dir>,SITE=<site env file>,ARM=<rr-fast|rr-ieee|rp|pr|pp-sdpa|pp-fa3>,TAG=<tag> g6_2node.sbatch
# Optional: STEPS (training steps, default 8), ROLLOUT_GPU_MEM (rollout gpu_memory_utilization, default the
# recipe's 0.5), NCCL_EXTRA ("VAR=value ..." exported on both nodes before Ray starts), BALLAST_FREE_MIB,
# G6_EXTRA (further Hydra overrides, see run_arm.sh), TRAIN_TIMEOUT (the trainer's time limit in s, default 20000).
set -u
: "${SITE:?}" "${ARM:?}" "${TAG:?}"
THIS=${THIS_DIR:?set THIS_DIR to this scripts directory (sbatch runs a copy of this file)}
source "$SITE"
export RUN=$WORK/runs/g6-$ARM-$TAG
mkdir -p "$RUN"
HEAD_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MASTER_ADDR=$(getent ahostsv4 "$HEAD_HOST" | awk 'NR==1{print $1}')
export RAY_PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "nodes=$SLURM_JOB_NUM_NODES arm=$ARM tag=$TAG" | tee "$RUN/job.txt"
# one in-place build of the RL-Kernel checkout on the head node, before either node starts Ray
bash "$THIS/build_check.sh" > "$RUN/build_check.log" 2>&1 || { echo "build/env check failed (see build_check.log)"; exit 3; }
# a launcher step may leave its own CPU and memory limits in the environment; srun would apply them to this step
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
# every CPU this job has on a node goes to that node's task (Ray and the dataloaders need them)
srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 bash "$THIS/node_entry.sh"
rc=$?
"$PY_BIN/python" "$THIS/summarize_g6.py" "$RUN" > "$RUN/summary.json" 2> "$RUN/summarize.err" || true
echo "job rc=$rc"
exit $rc
