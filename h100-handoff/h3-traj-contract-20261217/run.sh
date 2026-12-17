#!/usr/bin/env bash
# H3 shared trajectory contract on one H100:
#   run.sh <RLK> <CKPT> <WEIGHTS> <PROVIDER> <OVERLAY> <VLLM_OMNI> <PY> <OUT> STAGE
# STAGE: build | contract | fresh. Stage-resumable: a finished stage leaves <OUT>/<stage>.done.
set -euo pipefail
rlk=$1 ckpt=$2 weights=$3 provider=$4 overlay=$5 vllm_omni=$6 py=$7 out=$8 stage=$9
cd "$rlk"
[[ -z $(git status --porcelain) ]] || { echo "dirty tree" >&2; exit 2; }
mkdir -p "$out"
export PYTHONPATH="$rlk:$provider/src:$overlay:$vllm_omni"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false KERNEL_ALIGN_USE_FAST_MATH=0
export RL_KERNEL_H3_STRICT=1 RL_KERNEL_H3_WEIGHTS="$weights"
tc=$(mktemp -d /tmp/h3tc.XXXXXX); ti=$(mktemp -d /tmp/h3ti.XXXXXX)
export TRITON_CACHE_DIR="$tc" TORCH_KERNEL_CACHE_PATH="$ti"   # node-local, run-unique
done_or_run() {  # NAME CMD...
  local name=$1; shift
  [[ -f "$out/$name.done" ]] && { echo "skip $name"; return; }
  "$@" >"$out/$name.log" 2>&1
  touch "$out/$name.done"
}
case $stage in
build)
  git rev-parse HEAD >"$out/commit.txt"
  git -C "$provider" rev-parse HEAD >"$out/provider-commit.txt"
  "$py" -m pip freeze >"$out/pip-freeze.txt"
  "$py" setup.py build_ext --inplace >"$out/build.log" 2>&1
  [[ -z $(git status --porcelain) ]]
  "$py" - >"$out/environment.txt" <<'PY'
import importlib, torch, triton
from rl_engine.backends.extension import _C
h3 = importlib.import_module("rl_engine._H3_C")
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
print("capability", torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
print("_C in tree", _C.__file__.startswith(__import__("os").getcwd()))
print("_H3_C in tree", h3.__file__.startswith(__import__("os").getcwd()))
assert torch.cuda.get_device_capability(0) == (9, 0)
PY
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >>"$out/environment.txt" ;;
contract)
  done_or_run contract "$py" tools/validation/models/h3_trajectory_contract.py --checkpoint "$ckpt" \
    --output "$out/contract" --steps 30 --arms provider,candidate,candidate_strict ;;
fresh)
  done_or_run fresh "$py" tools/validation/models/h3_trajectory_contract.py --checkpoint "$ckpt" \
    --output "$out/contract" --steps 30 --arms provider,candidate,candidate_strict \
    --check-against "$out/contract" ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
rm -rf "$tc" "$ti"
echo "done $stage"
