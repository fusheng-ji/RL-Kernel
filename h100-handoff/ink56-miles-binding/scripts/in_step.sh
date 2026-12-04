#!/bin/bash
# Run a one-GPU stage (M0 or M1) inside an already running Miles-image container step that sees several GPUs
# (pyxis exposes all of the step's GPUs), pinned to one of them. Several of these may run in parallel in one
# 1 x 4 or 2 x 4 step, one per GPU (M1 peaks at about 58 GiB: never two on one GPU). No --overlap step is needed.
# usage (inside the container): WORK=<WORK> THIS=<THIS_DIR> RLK=<RLK> TAG=<tag> bash in_step.sh <gpu> <stage script>
#   <gpu>: physical GPU index as nvidia-smi numbers it (PCI bus order)
# Before the stage starts: after pinning, torch must see exactly one GPU, and the pinned GPU (only that one) must hold
# no compute process and less than 1 GiB; otherwise rc 96, nothing runs (rerun later with a new TAG).
set -u
: "${WORK:?}" "${THIS:?}" "${RLK:?}" "${TAG:?}"
GPU=$1; STAGE=$2; shift 2
export RUN=$WORK/ink56/runs/$(basename "$STAGE" .sh)-$TAG
mkdir -p "$RUN/tmp"
unset WANDB_API_KEY HF_TOKEN
export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_OFFLINE=1 TMPDIR=$RUN/tmp TRITON_CACHE_DIR=$RUN/triton
# CUDA's default order is fastest-first; PCI bus order makes CUDA_VISIBLE_DEVICES=<gpu> the card nvidia-smi -i <gpu> shows
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
{
  echo "pinned_gpu $GPU"
  nvidia-smi -i "$GPU" --query-gpu=index,pci.bus_id,name,memory.used,memory.total --format=csv,noheader
  echo "compute_apps [$(nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')]"
  python3 -c "import torch; print('torch_device_count', torch.cuda.device_count()); p=torch.cuda.get_device_properties(0); print('torch_device0', p.name, p.pci_bus_id if hasattr(p,'pci_bus_id') else '')"
} > "$RUN/pinned_gpu.txt" 2>&1
cat "$RUN/pinned_gpu.txt"
used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
apps=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -c .)
count=$(grep -oP '^torch_device_count \K[0-9]+' "$RUN/pinned_gpu.txt")
if [ "${count:-0}" != 1 ] || [ "${used:-99999}" -gt 1024 ] || [ "$apps" != 0 ]; then
  echo "pinned GPU check failed: torch_device_count=${count:-?} memory_used=${used:-?}MiB compute_apps=$apps; stage not started" \
    | tee -a "$RUN/pinned_gpu.txt"
  exit 96
fi
nvidia-smi -i "$GPU" --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 5 > "$RUN/gpu_mem.csv" 2>/dev/null &
MON=$!
bash "$STAGE" "$@"
rc=$?
kill $MON 2>/dev/null
echo "stage rc=$rc"
exit $rc
