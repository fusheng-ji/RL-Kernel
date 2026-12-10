#!/bin/bash
# INK-43..53 ablation probes + INK-23 / INK-34 / INK-71 sequence checks on one H100.
# Usage (from any directory):
#   W=<W> PY=<PY> WORK=<WORK> TAG=<TAG> ARITH=<v1|v2|v3> bash <THIS_DIR>/scripts/run_stage.sh A0 A1 A2 A3 A4 A5 A6 A7
# W    : detached worktree at the code commit below (clean)
# PY   : python inside the Miles image (torch 2.14.1+cu130, Triton 3.8.0); see run_image_1gpu.sbatch
# WORK : scratch directory holding models/Inkling-2-Mini-bf16; outputs go to
#        $WORK/ink56-abl-$TAG-$ARITH/<stage>/
# TAG  : new value for every rerun
# ARITH: the strict model's arithmetic contract (RL_KERNEL_INKLING2_ARITH), one arm per run
# Exactly one GPU must be visible to torch. Inside a multi-GPU step (pyxis sets
# NVIDIA_VISIBLE_DEVICES=all), pin one card with CUDA_VISIBLE_DEVICES=<k>; the
# idle check and the nvidia-smi records then look at card k only.
set -uo pipefail
EXPECTED_HEAD=38edd6b05be5fdf350371cb4fd2f78dc0cb7bfc1
EXPECTED_TREE=b4a5dc5fbb44bae55d5b5ecd9115f8ab08a65ae3
EXPECTED_CAP=${EXPECTED_CAP:-9.0}
EXPECTED_TORCH=${EXPECTED_TORCH:-2.14.1+cu130}
EXPECTED_TRITON=${EXPECTED_TRITON:-3.8.0}
THIS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${W:?set W}" "${PY:?set PY}" "${WORK:?set WORK}" "${TAG:?set TAG}" "${ARITH:?set ARITH (v1, v2 or v3)}"
case $ARITH in v1|v2|v3) ;; *) echo "ARITH must be v1, v2 or v3 (got $ARITH)"; exit 2 ;; esac
export RL_KERNEL_INKLING2_ARITH=$ARITH ARITH
RUN=$TAG-$ARITH
ROOT=$WORK/ink56-abl-$RUN
CKPT=$WORK/models/Inkling-2-Mini-bf16
SAMPLES=$THIS/reference/samples-tokens.json
REF=$THIS/reference/$ARITH
mkdir -p "$ROOT" "$WORK/tmp-ink56-abl-$RUN"
export PYTHONPATH=$W OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA index k == nvidia-smi index k
export TRITON_CACHE_DIR=$WORK/triton-cache-ink56-abl-$RUN TMPDIR=$WORK/tmp-ink56-abl-$RUN
cd "$W" || exit 2

head=$(git rev-parse HEAD) tree=$(git rev-parse 'HEAD^{tree}')
if [ "$head" != "$EXPECTED_HEAD" ] || [ "$tree" != "$EXPECTED_TREE" ]; then
  echo "wrong code commit: HEAD $head tree $tree (expected $EXPECTED_HEAD / $EXPECTED_TREE)"; exit 2
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "worktree is not clean"; git status --porcelain --untracked-files=no; exit 2
fi

# The nvidia-smi index of our card: the only card nvidia-smi lists, else the one
# index pinned in CUDA_VISIBLE_DEVICES. Empty if neither applies.
smi_sel() {
  local smi
  smi=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -c .)
  if [ "$smi" = 1 ]; then echo 0
  elif [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]]; then echo "$CUDA_VISIBLE_DEVICES"; fi
}

gpu_state() {  # memory and compute processes of our card only
  local sel; sel=$(smi_sel)
  if [ -z "$sel" ]; then
    echo "cannot tell which GPU is ours (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}')"; return
  fi
  echo "smi_index $sel used_mib $(nvidia-smi -i "$sel" --query-gpu=memory.used --format=csv,noheader,nounits)" \
       "total_mib $(nvidia-smi -i "$sel" --query-gpu=memory.total --format=csv,noheader,nounits)" \
       "compute_procs $(nvidia-smi -i "$sel" --query-compute-apps=pid --format=csv,noheader | grep -c .)"
}

check() {  # check.py <stage> <stage dir>: prints the gate lines and PASS/FAIL last
  "$PY" "$THIS/scripts/check.py" "$1" "$D" "$REF" > "$D/check.txt" 2>&1
  tail -1 "$D/check.txt"
}

stage_A0() {  # environment, toolchain, SM90, checkpoint identity, imports
  "$PY" - > "$D/env.txt" 2>&1 <<'EOF'
import sys, torch, triton
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__)
print("visible_gpus", torch.cuda.device_count())
print("device", torch.cuda.get_device_name(0))
print("capability", ".".join(map(str, torch.cuda.get_device_capability(0))))
import safetensors
print("safetensors", safetensors.__version__)
import rl_engine.models.inkling2.strict as s
from rl_engine.models.inkling2.strict.arith import arith_version
print("arith", arith_version())
import rl_engine.validation.ablation.inkling2.model_probes as p
print("imports_ok", s.__name__, p.__name__)
EOF
  local sel; sel=$(smi_sel)
  nvidia-smi ${sel:+-i "$sel"} --query-gpu=name,memory.total,driver_version,compute_cap --format=csv > "$D/gpu.txt" 2>&1
  echo "code_head $head" >> "$D/env.txt"; echo "code_tree $tree" >> "$D/env.txt"
  # Idle check on our card only: under 1 GiB used and no compute process before the stages.
  read -r _ _ _ used _ _ _ procs < <(gpu_state)
  if [ -n "$sel" ] && [ "${used:-x}" -lt 1024 ] 2>/dev/null && [ "${procs:-x}" = 0 ]; then
    echo "pinned_gpu_idle True" >> "$D/env.txt"
  else echo "pinned_gpu_idle False $(gpu_state)" >> "$D/env.txt"; fi
  (cd "$CKPT" && find . -type f -not -path './.cache/*' -print0 | sort -z | xargs -0 sha256sum) \
    | LC_ALL=C sort -k2 > "$D/checkpoint-bf16.sha256"
  if diff "$D/checkpoint-bf16.sha256" <(LC_ALL=C sort -k2 "$THIS/reference/checkpoint-bf16.sha256") \
      > "$D/checkpoint.diff"; then echo "checkpoint_identical True" >> "$D/env.txt"
  else echo "checkpoint_identical False" >> "$D/env.txt"; fi
  if grep -q "^capability $EXPECTED_CAP\$" "$D/env.txt" && grep -q '^visible_gpus 1$' "$D/env.txt" \
     && grep -q "^torch $EXPECTED_TORCH " "$D/env.txt" && grep -q "^triton $EXPECTED_TRITON\$" "$D/env.txt" \
     && grep -q '^imports_ok' "$D/env.txt" && grep -q '^checkpoint_identical True' "$D/env.txt" \
     && grep -q '^pinned_gpu_idle True' "$D/env.txt" && grep -q "^arith $ARITH\$" "$D/env.txt"
  then echo PASS; else echo FAIL; fi
}

stage_A1() {  # tiny random-weight tests (driver, INK-23 schedule, sequence contracts)
  "$PY" -m pytest -q -p no:cacheprovider -rfEs tests/models/inkling2/test_ablation_model_probes.py \
    tests/models/inkling2/test_sequence_contracts.py > "$D/pytest.txt" 2>&1
  echo "rc=$?" >> "$D/pytest.txt"
  check A1
}

stage_A2() {  # every ablation probe on the real weights
  timeout 14400 "$PY" scripts/inkling2_ablation_model_probes.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --skip-recompute --out "$D/probes" > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A2
}

stage_A3() {  # INK-23 recompute order + bitwise backward on the real weights
  timeout 7200 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check recompute --out "$D" > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A3
}

stage_A4() {  # INK-34 chunked prefill, cached decode, packing, unrelated-row invariance
  timeout 14400 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check ink34 --out "$D" > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A4
}

stage_A5() {  # INK-71 at 4096 tokens
  timeout 14400 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check long --length 4096 --chunk 1024 --decode 8 --out "$D" \
    > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A5
}

stage_A6() {  # INK-71 at 32768 tokens
  timeout 86400 "$PY" scripts/inkling2_sequence_model_checks.py --checkpoint "$CKPT" \
    --samples "$SAMPLES" --check long --length 32768 --chunk 4096 --decode 4 --log-scaling-probe --out "$D" \
    > "$D/run.log" 2>&1
  echo "rc=$?" >> "$D/run.log"
  check A6
}

stage_A7() {  # H100 vs B200 (information only, CPU)
  check A7
}

for s in "$@"; do
  case $s in A0|A1|A2|A3|A4|A5|A6|A7) ;; *) echo "unknown stage $s"; exit 2 ;; esac
  D=$ROOT/$s
  if [ -e "$D" ]; then echo "$D exists: use a new TAG"; exit 2; fi
  mkdir -p "$D"
  gpu_state > "$D/gpu_before.txt" 2>&1
  t0=$(date +%s)
  v=$("stage_$s")
  echo "$s $v $(( $(date +%s) - t0 ))s" | tee -a "$ROOT/verdicts.txt"
done

if [ -n "$(git -C "$W" status --porcelain --untracked-files=no)" ]; then
  echo "worktree changed during the run" | tee -a "$ROOT/verdicts.txt"
fi
