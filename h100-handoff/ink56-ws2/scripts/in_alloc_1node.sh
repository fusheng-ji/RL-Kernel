#!/bin/bash
# Run a one-node stage (W0 or W3) inside an allocation you already hold (for example the 2 x 4 exclusive H100
# allocation), on one chosen node, without submitting a job: one new job step there, `srun -N1 -n1 -w <node>`, with
# the node's 4 GPUs and the Miles image. Run it from the allocation's shell, outside any container. The two nodes
# may each run one stage at the same time (for example W0 on node-a and W3 on node-b).
# usage: WORK=<WORK> THIS=<THIS_DIR> RLK=<RLK> TAG=<tag> bash in_alloc_1node.sh <node> <stage script>
#   <node>: a host name of the allocation (`scontrol show hostnames "$SLURM_JOB_NODELIST"`)
# Same container, mounts, run directory and checks as run_1node.sbatch: the stage starts only if the step sees
# exactly 4 GPUs and none holds more than 1 GiB (gpu_idle_check.sh); otherwise rc 96 and nothing runs.
set -u
: "${WORK:?}" "${THIS:?}" "${RLK:?}" "${TAG:?}" "${SLURM_JOB_ID:?run inside an allocation}"
NODE=$1; STAGE=$2; shift 2
if ! scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -qx "$NODE"; then
  echo "node $NODE is not in this allocation"; exit 2
fi
export RUN=$WORK/ink56-ws2/runs/$(basename "$STAGE" .sh)-$TAG
mkdir -p "$RUN"
# WS2_* knobs (WS2_ARMS, WS2_ARITH, WS2_TPS, ...) reach the container through a file in the run directory: an
# allocation shell or batch script may carry SLURM_EXPORT_ENV=NONE, and then srun passes no environment at all.
for v in $(compgen -e | grep -E '^WS2_'); do printf 'export %s=%q\n' "$v" "${!v}"; done > "$RUN/.ws2_vars.sh"
srun -N1 -n1 -w "$NODE" --gres=gpu:4 \
     --container-image="$WORK/images/miles-inkling2-mini.sqsh" --container-remap-root --no-container-mount-home \
     --container-writable --container-mounts="$WORK:$WORK,$THIS:$THIS,$RLK:$RLK" --container-workdir=/root \
     bash -c ". $RUN/.ws2_vars.sh; unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
              WORK=$WORK THIS=$THIS RLK=$RLK RUN=$RUN TMPDIR=/tmp TRITON_CACHE_DIR=$RUN/triton; \
              bash $THIS/scripts/gpu_idle_check.sh $RUN/gpu_check_node0 || exit 96; \
              nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 5 > $RUN/gpu_mem_node0.csv 2>/dev/null & \
              bash $STAGE $*"
rc=$?
rm -f "$RUN/.ws2_vars.sh"
echo "stage rc=$rc"
exit $rc
