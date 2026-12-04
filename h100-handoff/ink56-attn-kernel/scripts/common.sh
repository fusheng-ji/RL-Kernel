# Sourced by every stage (inside the container). Stops the stage on wrong or busy hardware.
# The stage uses the one GPU that torch sees after CUDA_VISIBLE_DEVICES: a dedicated 1-GPU job,
# or one GPU of a 1x4 / 2x4 step pinned with CUDA_VISIBLE_DEVICES=<k> (see run_in_step.sh).
# Only that GPU is checked (found by UUID, so CUDA and nvidia-smi numbering may differ).
set -u
: "${RUN:?}" "${THIS:?}" "${REPO:?}" "${EXPECT_CC:?}"
# host names of this node, for collect.sh to redact (host.txt itself is never collected)
{ hostname -s; hostname -f 2>/dev/null; hostname; } | sort -u > "$RUN/host.txt"
read -r n cc uuid < <(python -c "
import torch
n = torch.cuda.device_count()
p = torch.cuda.get_device_properties(0) if n else None
print(n, f'{p.major}.{p.minor}' if p else '-', f'GPU-{p.uuid}' if p else '-')
")
echo "== CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}, GPUs seen by torch: $n" > "$RUN/gpu.txt"
if [ "$n" != 1 ]; then
  echo "expected exactly 1 GPU after CUDA_VISIBLE_DEVICES, torch sees $n" | tee -a "$RUN/gpu.txt"
  exit 96
fi
{
  echo "== gpu"
  nvidia-smi -i "$uuid" --query-gpu=name,compute_cap,memory.total,memory.used,driver_version \
    --format=csv,noheader
  echo "== compute apps on this GPU"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader \
    | grep -F "$uuid" | cut -d, -f2-
  echo "== cpus"; echo "nproc $(nproc)"
} >> "$RUN/gpu.txt" 2>&1
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "$cc" != "$EXPECT_CC" ]; then echo "compute capability $cc, expected $EXPECT_CC" | tee -a "$RUN/gpu.txt"; exit 95; fi
if [ -z "$used" ] || [ "$used" -gt 1024 ]; then echo "GPU busy: ${used:-?} MiB in use" | tee -a "$RUN/gpu.txt"; exit 96; fi
echo "gpu_check ok" | tee -a "$RUN/gpu.txt"
