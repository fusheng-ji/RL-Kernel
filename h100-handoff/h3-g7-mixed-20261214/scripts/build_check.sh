#!/bin/bash
# Head node, before Ray: both checkouts clean, RL-Kernel built in place (strict), imports resolve to the checkouts.
set -uo pipefail
source "$SITE"
for W in "$RLK_W" "$FORK_W"; do
  [[ $(git -C "$W" status --porcelain --untracked-files=no | wc -l) == 0 ]] || { echo "$W dirty"; exit 3; }
  echo "$(basename "$W") $(git -C "$W" log -1 --format='%H %s')" >> "$RUN/commits.txt"
done
export PATH=$PY_BIN:$CUDA_HOME/bin:$PATH
BT=$WORK/build-tmp/$SLURM_JOB_ID; mkdir -p "$BT"
cd "$RLK_W"
TMPDIR=$BT RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace \
  > "$RUN/build.log" 2>&1 || { echo "build failed"; exit 3; }
rm -rf "${BT:?}"
PYTHONPATH=$FORK_W:$RLK_W${OVERLAY:+:$OVERLAY} python - > "$RUN/env.txt" 2>&1 <<PY
import os, sys, torch, diffusers, vllm, vllm_omni, verl_omni
from rl_engine.backends.extension import _C
print("torch", torch.__version__, "diffusers", diffusers.__version__, "vllm", vllm.__version__, "cc", torch.cuda.get_device_capability(0))
ok = os.path.realpath(_C.__file__).startswith(os.path.realpath("$RLK_W") + "/") and \
     os.path.realpath(verl_omni.__file__).startswith(os.path.realpath("$FORK_W") + "/")
print("imports from the checkouts:", ok)
sys.exit(0 if ok else 3)
PY
