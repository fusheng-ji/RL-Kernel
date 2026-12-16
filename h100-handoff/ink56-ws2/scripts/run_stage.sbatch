#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH --mem=0
# Two nodes x 4 H100, one container per node (EP8 / FSDP2 over both). Partition, account, time and --output are
# given on the sbatch line.
# usage: sbatch --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=<tag> [--time=..] run_stage.sbatch <stage script> [args...]
# --exclusive: the Miles launcher runs pkill -9 sglang/miles/redis and enroot does not isolate PIDs.
set -u
: "${WORK:?}" "${THIS:?}" "${RLK:?}" "${TAG:?}"
STAGE=$1; shift
export RUN=$WORK/ink56-ws2/runs/$(basename "$STAGE" .sh)-$TAG
mkdir -p "$RUN"
HEAD_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
MASTER_ADDR=$(getent ahostsv4 "$HEAD_HOST" | awk 'NR==1{print $1}')
echo "nodes=$SLURM_JOB_NUM_NODES head_ip_set=$([ -n "$MASTER_ADDR" ] && echo yes || echo no)"
# WS2_* knobs (WS2_ARMS, WS2_ARITH, WS2_SOCKET_IFNAME, ...) reach the container through a file in the run directory:
# an allocation shell or batch script may carry SLURM_EXPORT_ENV=NONE, and then srun passes no environment at all.
for v in $(compgen -e | grep -E '^WS2_'); do printf 'export %s=%q\n' "$v" "${!v}"; done > "$RUN/.ws2_vars.sh"
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
srun --ntasks-per-node=1 --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$THIS:$THIS,$RLK:$RLK" --container-workdir=/root \
     bash -c ". $RUN/.ws2_vars.sh; unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
              WORK=$WORK THIS=$THIS RLK=$RLK RUN=$RUN MASTER_ADDR=$MASTER_ADDR TMPDIR=/tmp TRITON_CACHE_DIR=$RUN/triton NCCL_EXTRA='${NCCL_EXTRA:-}'; \
              bash $THIS/scripts/node_entry.sh $STAGE $*"
rc=$?
rm -f "$RUN/.ws2_vars.sh"
echo "stage rc=$rc"
exit $rc
