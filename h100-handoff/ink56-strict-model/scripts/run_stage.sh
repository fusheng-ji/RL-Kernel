#!/bin/bash
# INK-56 strict model on one H100: run one stage. Placeholders come from the environment:
#   W     detached worktree of the tested tree (this README's commit's parent)
#   WORK  directory holding models/Inkling-2-Mini-bf16 and the outputs (runs/)
#   THIS  this folder (h100-handoff/ink56-strict-model inside W)
#   PY    the Python of the existing environment (no installs)
#   TAG   run tag; a rerun always gets a new TAG
#   ARITH v1, v2 or v3 (P2 and P3 only): RL_KERNEL_INKLING2_ARITH for the run
#   PIN_GPU  optional: the nvidia-smi index of the GPU to use; it becomes CUDA_VISIBLE_DEVICES here, inside
#            the container (srun resets CUDA_VISIBLE_DEVICES for a step, so pin with PIN_GPU, not with it).
# Usage: run_stage.sh P0|P1|P2|P3
# P0-P2 first check the GPU (exit 96, not a result, if it fails): exactly one GPU visible to torch,
# and the pinned physical GPU (nvidia-smi -i, matched by PCI bus id) holds less than 1 GiB.
set -u
STAGE=$1
if [ -n "${PIN_GPU:-}" ]; then export CUDA_VISIBLE_DEVICES=$PIN_GPU; fi
: "${W:?}" "${WORK:?}" "${THIS:?}" "${PY:?}" "${TAG:?}"
# Gate runs use the contract's backends: no per-operator override.
unset RL_KERNEL_INKLING2_GEMM_BACKEND RL_KERNEL_INKLING2_ATTENTION_BACKEND
unset RL_KERNEL_INKLING2_MOE_BACKEND RL_KERNEL_INKLING2_STRICT_DEBUG
# Triton's bundled ptxas, as for the B200 references: another ptxas build (e.g. CUDA's, which
# flashinfer.triton selects) assembles some v3 kernels to other bits. The kernel id records the build.
unset TRITON_PTXAS_PATH TRITON_PTXAS_BLACKWELL_PATH
case $STAGE in
P2|P3)
  : "${ARITH:?set ARITH=v1, v2 or v3}"
  case $ARITH in v1|v2|v3) ;; *) echo "ARITH must be v1, v2 or v3"; exit 2;; esac
  export RL_KERNEL_INKLING2_ARITH=$ARITH
  OUT=$WORK/runs/$STAGE-$ARITH-$TAG;;
*) unset RL_KERNEL_INKLING2_ARITH; OUT=$WORK/runs/$STAGE-$TAG;;
esac
if [ -e "$OUT" ]; then echo "refusing to overwrite $OUT: use a new TAG"; exit 2; fi
mkdir -p "$OUT"
export PYTHONPATH=$W OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=$OUT/triton-cache TMPDIR=$OUT/tmp
mkdir -p "$TMPDIR"
CKPT=$WORK/models/Inkling-2-Mini-bf16
cd "$W"
exec > >(tee "$OUT/stage.log") 2>&1
date -u
echo "stage=$STAGE tag=$TAG tree=$(git -C "$W" rev-parse HEAD)"
git -C "$W" status --porcelain --untracked-files=no | head
GPU=""
gpu_check() {
  # torch sees one GPU; find its physical index for nvidia-smi through the PCI bus id
  # (printed only as MATCH / MISMATCH, never written to the outputs).
  local info count bus phys used
  info=$("$PY" -c "import torch
n = torch.cuda.device_count()
p = torch.cuda.get_device_properties(0) if n else None
print(n, '%08X:%02X:%02X.0' % (p.pci_domain_id, p.pci_bus_id, p.pci_device_id) if p else '-')") || { echo "GPU_CHECK_FAILED: torch cannot query CUDA"; exit 96; }
  count=${info%% *}; bus=${info#* }
  if [ "$count" != 1 ]; then
    echo "GPU_CHECK_FAILED: torch sees $count GPUs; pin one with PIN_GPU=<k>"; exit 96
  fi
  phys=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' -v b="$bus" 'toupper($2)==b {print $1}')
  if [ -z "$phys" ]; then echo "GPU_CHECK_FAILED: pinned GPU not found by nvidia-smi (PCI MISMATCH)"; exit 96; fi
  used=$(nvidia-smi -i "$phys" --query-gpu=memory.used --format=csv,noheader,nounits)
  nvidia-smi -i "$phys" --query-gpu=index,name,memory.used,memory.total --format=csv > "$OUT/gpu_check.txt"
  echo "visible=${CUDA_VISIBLE_DEVICES:-unset} nvidia_smi_index=$phys pci=MATCH used_mib=$used" >> "$OUT/gpu_check.txt"
  cat "$OUT/gpu_check.txt"
  if [ "$used" -gt 1024 ]; then
    echo "GPU_CHECK_FAILED: GPU $phys already holds ${used} MiB; it must be idle"; exit 96
  fi
  GPU=$phys
}
case $STAGE in P0|P1|P2) gpu_check;; esac
case $STAGE in
P0)
  nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total,memory.used,compute_cap --format=csv > "$OUT/gpu.txt"
  "$PY" -c "import sys,torch,triton,safetensors;print(sys.version.split()[0],torch.__version__,torch.version.cuda,triton.__version__,safetensors.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability())" > "$OUT/env.txt"
  cat "$OUT/gpu.txt" "$OUT/env.txt"
  (cd "$CKPT" && find . -type f -not -path './.cache/*' -print0 | sort -z | xargs -0 sha256sum) > "$OUT/checkpoint-bf16.sha256"
  # Order-insensitive (sort order depends on the locale).
  if diff <(LC_ALL=C sort -k2 "$OUT/checkpoint-bf16.sha256") "$THIS/reference/checkpoint-bf16.sha256" > "$OUT/checkpoint.diff"; then
    echo CHECKPOINT_IDENTICAL; else echo CHECKPOINT_DIFFERS; head "$OUT/checkpoint.diff"; fi
  "$PY" -c "import rl_engine.models.inkling2.strict as s; c=s.StrictInkling2Config.from_hf('$CKPT'); print('config_matches_default', c == s.StrictInkling2Config(), 'visits', c.num_visits)"
  ;;
P1)
  # The whole suite under each arith (the v2/v3 tests set ARITH themselves); the
  # v2/v3 backward-determinism tests are reported separately and are not a gate.
  for A in v1 v2 v3; do
    RL_KERNEL_INKLING2_ARITH=$A timeout 3600 "$PY" -m pytest -q -p no:cacheprovider \
      tests/models/inkling2/test_strict_model.py -k "not deterministic" --durations=8 > "$OUT/pytest-$A.log" 2>&1
    echo "pytest ARITH=$A rc=$?"; tail -3 "$OUT/pytest-$A.log"
  done
  timeout 1800 "$PY" -m pytest -q -p no:cacheprovider tests/models/inkling2/test_strict_model.py \
    -k deterministic > "$OUT/determinism.log" 2>&1
  if [ $? -eq 0 ]; then echo "V2_V3_BACKWARD_DETERMINISTIC"; else echo "V2_V3_BACKWARD_NOT_DETERMINISTIC (information, not a gate)"; grep -E "not deterministic for|FAILED" "$OUT/determinism.log" | head -4; fi
  ;;
P2)
  nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv > "$OUT/gpu_before.txt"; cat "$OUT/gpu_before.txt"
  timeout 14400 "$PY" "$THIS/scripts/p2_check.py" "$W" "$CKPT" "$THIS/reference/b200-native-samples.json" "$OUT" > "$OUT/run.log" 2>&1
  echo "p2 rc=$?"; tail -3 "$OUT/run.log"
  "$PY" "$THIS/scripts/p2_gate.py" "$OUT/report.json" "$ARITH" | tee "$OUT/gate.txt"
  ;;
P3)
  P2OUT=${P2OUT:?set P2OUT to the green P2 run directory of the same ARITH}
  "$PY" "$THIS/scripts/p3_compare_b200.py" "$THIS/reference/b200-export-$ARITH.json" "$P2OUT/export.json" "$OUT/h100_vs_b200.json"
  ;;
*) echo "unknown stage $STAGE"; exit 2;;
esac
date -u
