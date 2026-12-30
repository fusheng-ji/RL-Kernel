#!/usr/bin/env bash
# Check both checkouts, build rl_engine._C on an H100 (the C++ code changed since pilot a), write the
# tree's own egg-info (its entry points are how AReaL and vLLM find RL-Kernel) and check the imports.
# usage (login shell): bash t19s_build.sh JOB        -> runs itself as one step on node-a
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19s_env.sh"
if [ "${1:-}" != "--inner" ]; then
  t19s_as_step "${1:?job id}" t19s_build "$D/t19s_build.sh" "$T19S_OUT/build/build.log"; exit $?
fi

B=$T19S_OUT/build; C=$B/build-check.txt
fail() { echo "BUILD STOP: $*" | tee -a "$C"; exit 1; }
: > "$C"
head=$(git -C "$T19S_TREE" rev-parse --short=9 HEAD) || fail "no git tree at T19S_TREE"
[ "$(git -C "$T19S_TREE" rev-parse --abbrev-ref HEAD)" = "$T19S_BRANCH" ] || fail "T19S_TREE is not on $T19S_BRANCH"
for t in "$T19S_TREE" "$T19S_AREAL"; do
  [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] || fail "local changes in $t"
done
[ "$(realpath "$D")" = "$(realpath "$T19S_TREE/h100-handoff/rfc872-t19-smoke-20261225")" ] || fail "run the scripts of T19S_TREE itself"
echo "tree: t19s $head" >> "$C"

t19s_bundle_env
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c >> "$C"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cc", torch.cuda.get_device_capability())' >> "$C" 2>&1
command -v ninja >/dev/null && echo "ninja: yes" >> "$C" || echo "ninja: no (slow build)" >> "$C"
cd "$T19S_TREE" || fail "cd T19S_TREE"
t0=$SECONDS
MAX_JOBS=${MAX_JOBS:-32} PYTHONPATH="" python setup.py build_ext --inplace || fail "build_ext failed"
echo "build seconds: $((SECONDS - t0))" >> "$C"
PYTHONPATH="" python setup.py egg_info || fail "egg_info failed"
grep -q "areal.megatron_numerics_backends" "$T19S_TREE"/*.egg-info/entry_points.txt || fail "no AReaL entry point in the egg-info"
echo "t19s $head" > "$T19S_TREE/RLK_TREE_ID"
cd "$B" && python "$D/t19s_imports.py" "t19s $head" >> "$C" 2>> "$B/build.log" || fail "import check failed"
# Single-launch attention and RoPE must give the bits of the paths they replace on this GPU.
# Off SM90 the tests skip themselves, and the line below says so.
(cd "$T19S_TREE" && PYTHONDONTWRITEBYTECODE=1 timeout 600 python -m pytest -q -p no:cacheprovider \
  tests/backends/cuda/test_strict_fastpaths_sm90.py) > "$B/fastpaths.txt" 2>&1 \
  || fail "fast path bit check failed, see $B/fastpaths.txt"
echo "fast path bits: $(tail -1 "$B/fastpaths.txt")" >> "$C"
# The cached cuBLASLt GEMM, on in B1 and B2, must give torch.mm's bits on this GPU.
(cd "$T19S_TREE" && CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 PYTHONDONTWRITEBYTECODE=1 \
  timeout 600 python -m pytest -q -p no:cacheprovider \
  tests/backends/cuda/test_det_gemm_cublaslt_cached.py) > "$B/gemm-cache.txt" 2>&1 \
  || fail "cached GEMM bit check failed, see $B/gemm-cache.txt"
echo "cached GEMM bits: $(tail -1 "$B/gemm-cache.txt")" >> "$C"
echo "BUILD OK" >> "$C"
