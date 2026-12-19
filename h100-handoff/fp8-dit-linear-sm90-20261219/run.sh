#!/usr/bin/env bash
# The FP8 DiT linear on SM90. Environment variables:
#   RLK PY OUT CUDA_HOME DEEPGEMM, and CKPT WEIGHTS PROVIDER OVERLAY for the traj stage (see README.md)
#   bash run.sh build|ops|probe|traj|bench|check
# After build, the other stages are independent and may run at the same time on different GPUs.
# Every command is logged to <OUT>/<stage>/<command>.log and its exit code to <OUT>/rc/<stage>.tsv; a failed
# command does not stop the later ones. A stage runs once: to run it again, move its directory away first.
set -uo pipefail
stage=${1:?stage}
: "${RLK:?}" "${PY:?}" "${OUT:?}" "${CUDA_HOME:?}"
here=$RLK/h100-handoff/fp8-dit-linear-sm90-20261219
cd "$RLK" || exit 2
[[ -z $(git status --porcelain) ]] || { echo "dirty tree" >&2; exit 2; }
if [[ $stage == check ]]; then exec "$PY" "$here/check.py" "$OUT"; fi
case $stage in build|ops|probe|traj|bench) ;; *) echo "unknown stage $stage" >&2; exit 2 ;; esac
[[ $stage == build || -f $OUT/build/ok ]] || { echo "run build first" >&2; exit 2; }
d=$OUT/$stage
[[ ! -e $d ]] || { echo "$d exists" >&2; exit 4; }
mkdir -p "$d" "$OUT/rc"

export PYTHONPATH="$RLK${DEEPGEMM:+:$DEEPGEMM}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 MAX_JOBS=16
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false KERNEL_ALIGN_USE_FAST_MATH=0
export RL_KERNEL_H3_STRICT=1 # a build-time flag: the H3 extension is built with it or not at all
export PATH="$(dirname "$PY"):$CUDA_HOME/bin:$PATH" CUDA_HOME
cache=$(mktemp -d "${LOCAL_TMP:-/tmp}/fp8sm90.XXXXXX") || exit 2 # node-local, one per stage
trap 'rm -rf "$cache"' EXIT
mkdir "$cache/tmp"
export TMPDIR="$cache/tmp" TRITON_CACHE_DIR="$cache/triton" TORCH_KERNEL_CACHE_PATH="$cache/torch"
export DG_JIT_CACHE_DIR="$cache/deepgemm" DG_CACHE_DIR="$cache/deepgemm"

failed=0
run() { # NAME CMD...
  local name=$1 t0=$SECONDS rc=0
  shift
  "$@" >"$d/$name.log" 2>&1 || rc=$?
  ((rc == 0)) || failed=1
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - t0))" | tee -a "$OUT/rc/$stage.tsv"
}
tool() { local name=$1 script=$2; shift 2; run "$name" "$PY" "tools/validation/models/$script.py" "$@"; }
tests() { run "${1:?}" "$PY" -m pytest -q -p no:cacheprovider "${@:2}"; }

case $stage in
build)
  git rev-parse HEAD >"$d/commit.txt"
  run build_ext "$PY" setup.py build_ext --inplace
  run environment "$PY" "$here/environment.py" "$d/environment.json"
  tests golden tests/ops/gemm/test_fp8_dit_linear_golden.py
  [[ -z $(git status --porcelain) ]] || { echo "the build left a dirty tree" >&2; failed=1; }
  ((failed)) || touch "$d/ok" ;;
ops) # the SM90 branch of the operator's own code: strided FP32 scales, no UE8M0 cast on the host
  run backend "$PY" -c 'import json, torch
from rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear import resolve_backend
name, module, capability = resolve_backend(torch.device("cuda", 0))
print(json.dumps({"backend": name, "module": getattr(module, "__name__", None),
                  "version": capability.version, "nvcc": capability.nvcc_version,
                  "num_sms": capability.num_sms}))'
  if ((failed)); then
    echo "DeepGEMM unavailable or no SM90 backend: the FP8 stages are NOT RUN" | tee "$d/not-run.txt"
  else
    tests cuda tests/ops/gemm/test_fp8_dit_linear_cuda.py
    tests trajectory tests/validation/trajectory
    tests regression tests/ops/gemm tests/validation/operators tests/contracts
  fi ;;
probe) # no checkpoint: the question is what this GPU's BLAS does, not what H3 does.
  # The sweep is wider than the B200 one on purpose: SM90's window is the unknown.
  tool probe h3_batch_probe --output "$d/probe.json" --rows 12 264 925 3160 \
    --row-sweep 4 8 16 32 48 60 64 77 96 120 128 144 160 192 240 256 320 384 512 925 1024 2880 3160 ;;
traj)
  : "${CKPT:?}" "${WEIGHTS:?}" "${PROVIDER:?}" "${OVERLAY:?}"
  export PYTHONPATH="$PYTHONPATH:$PROVIDER/src:$OVERLAY" RL_KERNEL_H3_WEIGHTS="$WEIGHTS"
  for preset in fixture medium; do # the default recipe: 312 linears in FP8, ordered FP32 heads
    tool "default-$preset" h3_fp8_trajectory --checkpoint "$CKPT" --output "$d/$preset" \
      --layout-preset "$preset" --steps 4 --bf16-reference
  done
  # the control: without the refiner's linears the B200 trajectory diverges at 3160 rows
  tool no-refiner-medium h3_fp8_trajectory --checkpoint "$CKPT" --output "$d/no-refiner" \
    --layout-preset medium --steps 4 --no-quantize-refiner
  for preset in fixture medium; do # which module of the unquantized model differs first
    tool "first-divergence-$preset" h3_first_divergence --checkpoint "$CKPT" \
      --output "$d/divergence-$preset.json" --layout-preset "$preset"
  done
  tool logprob h3_fp8_logprob --results "$d/medium" --output "$d/logprob-kl.json" ;;
bench)
  run bench "$PY" "$here/bench.py" "$d/bench.json" ;;
esac

printf 'stage %s finished with failed=%s\n' "$stage" "$failed"
exit "$failed"
