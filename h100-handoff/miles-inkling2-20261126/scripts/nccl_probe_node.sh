#!/bin/bash
# Per node, inside the container: run nccl_p2p_probe.py once per NCCL variant (both nodes in step, one port each).
# V0 is the H2 trainer setting (the image and miles give the trainer NCCL_CUMEM_ENABLE=0, NCCL_NVLS_ENABLE=1).
# The other variants change one setting each; NCCL logs "<VAR> set by environment" for each one, so the log shows it took.
set -u
N=${SLURM_NODEID:?}
bash "$THIS/scripts/gpu_idle_check.sh" "$RUN/gpu_check_node$N" > /dev/null 2>&1 || { echo "node $N busy"; exit 96; }
base="NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,P2P,NET,PROXY"
VARIANTS=(
  "V0_h2|"
  "V1_runtime_connect0|NCCL_RUNTIME_CONNECT=0"
  "V2_p2p_pxn0|NCCL_P2P_PXN_LEVEL=0"
  "V3_cumem1|NCCL_CUMEM_ENABLE=1"
  "V4_pxn_disable1|NCCL_PXN_DISABLE=1"
)
port=29611
for v in "${VARIANTS[@]}"; do
  name=${v%%|*}; extra=${v#*|}
  mkdir -p "$RUN/$name"
  # torchrun needs both nodes; each variant waits for the other node's previous variant to end (by file)
  if [ "$N" = 1 ]; then
    for i in $(seq 120); do [ -e "$RUN/$name/.go" ] && break; sleep 5; done
  else
    touch "$RUN/$name/.go"
  fi
  start=$(date +%s)
  env $base $extra VARIANT=$name PROBE_TIMEOUT=120 \
    timeout --kill-after=30 300 torchrun --nnodes=2 --nproc-per-node=4 --node-rank="$N" \
      --master-addr="$MASTER_ADDR" --master-port=$port "$THIS/scripts/nccl_p2p_probe.py" \
      > "$RUN/$name/node$N.log" 2>&1
  rc=$?
  echo "$name node$N rc=$rc seconds=$(( $(date +%s) - start )) extra=${extra:-none} last=$(grep -E "^\[ *[0-9.]+s\] $name" "$RUN/$name/node$N.log" | tail -1)" \
    | tee -a "$RUN/verdict_node$N.txt"
  [ "$N" = 1 ] && touch "$RUN/$name/.done1"
  if [ "$N" = 0 ]; then
    for i in $(seq 60); do [ -e "$RUN/$name/.done1" ] && break; sleep 5; done
  fi
  pkill -9 -f nccl_p2p_probe.py 2>/dev/null; sleep 10
  port=$((port + 1))
done
[ "$N" = 0 ] && cat "$RUN"/verdict_node*.txt > "$RUN/verdict.txt"
exit 0
