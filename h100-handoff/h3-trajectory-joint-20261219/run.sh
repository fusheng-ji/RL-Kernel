#!/usr/bin/env bash
# H3 trajectory joint run on one H100 per stage. Settings come from the environment:
#   RLK CKPT WEIGHTS PROVIDER OVERLAY PY OUT CUDA_HOME, and DEEPGEMM for the fp8 stage (see README.md)
#   bash run.sh build|strict|dual|policy|tiers|fp8|gate|check
# After build, the other stages are independent and may run at the same time on different GPUs.
# Every command is logged to <OUT>/<stage>/<command>.log and its exit code to <OUT>/rc/<stage>.tsv; a failed
# command does not stop the later ones. A stage runs once: to run it again, move its directory away first.
set -uo pipefail
stage=${1:?stage}
: "${RLK:?}" "${CKPT:?}" "${WEIGHTS:?}" "${PROVIDER:?}" "${OVERLAY:?}" "${PY:?}" "${OUT:?}" "${CUDA_HOME:?}"
here=$RLK/h100-handoff/h3-trajectory-joint-20261219
cd "$RLK" || exit 2
[[ -z $(git status --porcelain) ]] || { echo "dirty tree" >&2; exit 2; }
if [[ $stage == check ]]; then exec "$PY" "$here/check.py" "$OUT"; fi
case $stage in build|strict|dual|policy|tiers|fp8|gate) ;; *) echo "unknown stage $stage" >&2; exit 2 ;; esac
[[ $stage == build || -f $OUT/build/ok ]] || { echo "run build first" >&2; exit 2; }
d=$OUT/$stage
[[ ! -e $d ]] || { echo "$d exists" >&2; exit 4; }
mkdir -p "$d" "$OUT/rc"

export PYTHONPATH="$RLK:$PROVIDER/src:$OVERLAY" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 MAX_JOBS=16
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false KERNEL_ALIGN_USE_FAST_MATH=0
export RL_KERNEL_H3_STRICT=1 RL_KERNEL_H3_WEIGHTS="$WEIGHTS" PATH="$(dirname "$PY"):$CUDA_HOME/bin:$PATH" CUDA_HOME
cache=$(mktemp -d "${LOCAL_TMP:-/tmp}/h3j.XXXXXX") || exit 2 # node-local, one per stage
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
tests() { run pytest "$PY" -m pytest -q -p no:cacheprovider "$@"; }

case $stage in
build)
  git rev-parse HEAD >"$d/commit.txt"
  git -C "$PROVIDER" rev-parse HEAD >"$d/provider-commit.txt"
  run build_ext "$PY" setup.py build_ext --inplace
  run environment "$PY" "$here/environment.py" "$d/environment.json"
  tests tests/contracts tests/models/minimax_h3/test_h3_dual_trajectory_tool.py \
    tests/models/minimax_h3/test_h3_live_trajectory_adapter.py
  [[ -z $(git status --porcelain) ]] || { echo "the build left a dirty tree" >&2; failed=1; }
  ((failed)) || touch "$d/ok" ;;
strict)
  arms=(--checkpoint "$CKPT" --output "$d" --steps 30 --arms provider,candidate,candidate_strict)
  tool contract h3_trajectory_contract "${arms[@]}"
  tool fresh h3_trajectory_contract "${arms[@]}" --check-against "$d" ;;
dual)
  for seed in 420539 11 22 33; do
    tool "$seed" h3_dual_trajectory --checkpoint "$CKPT" --seed "$seed" --output "$d/seed-$seed"
  done ;;
policy)
  for s in g1:mini,tiny n1:tiny n1-fresh:tiny; do
    tool "${s%%:*}" h3_policy_gate --checkpoint "$CKPT" --output "$d" --stage "${s%%:*}" --geometries "${s#*:}"
  done ;;
tiers) # the bounds in the repository hold for SM100 only, so this GPU calibrates its own
  tool calibrate h3_consistency_tiers calibrate --checkpoint "$CKPT" --output "$d" --steps 30
  for s in rollout verify; do
    tool "$s" h3_consistency_tiers "$s" --checkpoint "$CKPT" --output "$d" --steps 30 --bounds "$d/bounds.json"
  done ;;
fp8)
  [[ -z ${DEEPGEMM:-} ]] || export PYTHONPATH="$PYTHONPATH:$DEEPGEMM"
  run backend "$PY" -c 'import torch
from rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear import resolve_backend
name, module, capability = resolve_backend(torch.device("cuda", 0))
print(name, capability.version, capability.nvcc_version, capability.num_sms)'
  if ((failed)); then
    echo "DeepGEMM unavailable: fp8 is NOT RUN" | tee "$d/not-run.txt"
  else
    tests tests/ops/gemm/test_fp8_dit_linear_cuda.py tests/validation/trajectory
    tool trajectory h3_fp8_trajectory --checkpoint "$CKPT" --output "$d" --steps 4 --ordered-fp32-heads \
      --bf16-reference
    tool logprob h3_fp8_logprob --results "$d" --output "$d/logprob-kl.json"
  fi ;;
gate)
  export OMP_NUM_THREADS=8
  "$PY" - "$CKPT" "$d" <<'PY'
import json, secrets, sys
from pathlib import Path
out = Path(sys.argv[2])
prefix = "rl_engine.validation.kernel_agent"
h3 = {"checkpoint": sys.argv[1], "seed": 930001, "num_steps": 30, "latent": 16}
small = {"seed": 930002, "num_steps": 8, "video_tokens": 60, "audio_tokens": 20}
targets = {
    "h3": [{"factory": f"{prefix}.h3_target:h3", "options": h3}],
    "small": [
        {"factory": f"{prefix}.mini_dit:mini_dit", "options": {"profile": p, **small, **heads}}
        for p, heads in (("h3_h56_d128_r48", {"heads": 8}), ("ltx_video_h32_d128_r64", {}))
    ],
}
for name, value in targets.items():
    (out / f"targets-{name}.json").write_text(json.dumps(value))
(out / "heldout-seed.txt").write_text(str(100000 + secrets.randbelow(900000)))
PY
  tests tests/validation/kernel_agent -k handwritten_triton
  # The stages at which the bad kernels must be stopped are declared for the small targets. On H3 only the
  # correct kernel and the one-bit defect run: cached_result, for one, is already stopped in the replay there.
  selfcheck() {
    local target=$1; shift
    run "$target" "$PY" -m rl_engine.validation.kernel_agent.selfcheck --out "$d/$target" \
      --references "$d/references-$target" --heldout-seed-file "$d/heldout-seed.txt" \
      --targets "$d/targets-$target.json" "$@"
  }
  selfcheck h3 --only handwritten last_bit
  selfcheck small
  find "$d" -name '*.safetensors' -delete ;; # several GB of judge inputs and outputs, never collected
esac
[[ -z $(git status --porcelain) ]] || { echo "dirty tree after $stage" >&2; failed=1; }
echo "$stage finished, failed=$failed"
exit "$failed"
