# Sourced by every stage (inside the container). Stops the stage on wrong or busy hardware.
set -u
: "${RUN:?}" "${THIS:?}" "${REPO:?}" "${EXPECT_CC:?}"
# host names of this node, for collect.sh to redact (host.txt itself is never collected)
{ hostname -s; hostname -f 2>/dev/null; hostname; } | sort -u > "$RUN/host.txt"
{
  echo "== gpu"; nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader
  echo "== compute apps"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  echo "== cpus"; echo "nproc $(nproc)"
} > "$RUN/gpu.txt" 2>&1
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "$n" != 1 ]; then echo "expected 1 visible GPU, got $n" | tee -a "$RUN/gpu.txt"; exit 96; fi
if [ "$cc" != "$EXPECT_CC" ]; then echo "compute capability $cc, expected $EXPECT_CC" | tee -a "$RUN/gpu.txt"; exit 95; fi
if [ "$used" -gt 1024 ]; then echo "GPU busy: ${used} MiB in use" | tee -a "$RUN/gpu.txt"; exit 96; fi
echo "gpu_check ok" | tee -a "$RUN/gpu.txt"
