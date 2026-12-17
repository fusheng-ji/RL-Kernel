#!/usr/bin/env bash
# H3 layout-drift probe on one H100:
#   run.sh <RLK> <CKPT> <WEIGHTS> <PROVIDER> <OVERLAY> <PY> <OUT> STAGE
# STAGE: build | probe. A finished stage leaves <OUT>/<stage>.done.
set -euo pipefail
rlk=$1 ckpt=$2 weights=$3 provider=$4 overlay=$5 py=$6 out=$7 stage=$8
cd "$rlk"
[[ -z $(git status --porcelain) ]] || { echo "dirty tree" >&2; exit 2; }
mkdir -p "$out"
export PYTHONPATH="$rlk:$provider/src:$overlay"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false KERNEL_ALIGN_USE_FAST_MATH=0
export RL_KERNEL_H3_STRICT=1 RL_KERNEL_H3_WEIGHTS="$weights"
tc=$(mktemp -d /tmp/h3tc.XXXXXX); ti=$(mktemp -d /tmp/h3ti.XXXXXX)
export TRITON_CACHE_DIR="$tc" TORCH_KERNEL_CACHE_PATH="$ti"   # node-local, run-unique
case $stage in
build)
  [[ -f "$out/build.done" ]] && { echo "skip build"; exit 0; }
  git rev-parse HEAD >"$out/commit.txt"
  git -C "$provider" rev-parse HEAD >"$out/provider-commit.txt"
  "$py" setup.py build_ext --inplace >"$out/build.log" 2>&1
  [[ -z $(git status --porcelain) ]]
  "$py" - >"$out/environment.txt" <<'PY'
import importlib, os, torch, triton
from rl_engine.backends.extension import _C
h3 = importlib.import_module("rl_engine._H3_C")
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
print("cublas", torch.backends.cuda.preferred_blas_library())
print("capability", torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
print("_C in tree", _C.__file__.startswith(os.getcwd()))
print("_H3_C in tree", h3.__file__.startswith(os.getcwd()))
assert torch.cuda.get_device_capability(0) == (9, 0)
PY
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >>"$out/environment.txt"
  touch "$out/build.done" ;;
probe)
  [[ -f "$out/probe.done" ]] && { echo "skip probe"; exit 0; }
  "$py" "$rlk/h100-handoff/h3-layout-drift-20261217/probe_layout.py" "$ckpt" \
    "$out/probe-layout.json" >"$out/probe.log" 2>&1
  touch "$out/probe.done" ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
rm -rf "$tc" "$ti"
echo "done $stage"
