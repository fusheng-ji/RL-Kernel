#!/usr/bin/env bash
# Round 3: prepare the two RL-Kernel trees of the #907 review-fix check. "fix" = this branch (round 1 +
# task 22 + the review fix); "after" = the round-1/2 tree (handoff/h100-rfc872-t22-strict-perf-20261201
# at 1cafdb26d). Checks both revisions, builds rl_engine._C in each tree on an H100 (sm90), tags each tree
# with RLK_TREE_ID and checks what each import exposes. The round-1 "before" tree is not used.
# Both trees are built with KERNEL_ALIGN_DET_GEMM_SM90=1 so tier 0F can run the SM90 GEMM and FFN rows of
# rr_fastpath_sm90.py. The AReaL strict arms do not use those kernels (launch.py selects
# RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk); the flag adds -DRL_KERNEL_ENABLE_SM90, read only by
# csrc/cuda/gemm/det_gemm_kernel.cu, and the sm_90a target the round-1/2 builds already used.
# usage (login shell): bash rr_build_r3.sh JOB       -> runs itself as one step on node-a
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
AFTER_SHA=1cafdb26d   # rounds 1 and 2 ("after" = round 1 + task 22 at 16b646808)
FIX_CODE=60ff15493    # merge of the review fix (684e4cdbd) into AFTER_SHA; code of the fix tree
REVIEW_FIX=684e4cdbd

if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
  mkdir -p "$RR_OUT/build"
  srun --jobid="$J" --overlap -w "${N[0]}" --ntasks=1 -c "$CPN" -J rr_build \
    bash "$D/rr_build_r3.sh" --inner > "$RR_OUT/build/build-r3.log" 2>&1
  rc=$?; log "rr_build_r3 exit=$rc (log: build/build-r3.log)"; exit $rc
fi

B=$RR_OUT/build
C=$B/build-check-r3.txt
fail() { echo "BUILD STOP: $*" | tee -a "$C"; exit 1; }
: > "$C"
fx_head=$(git -C "$RR_TREE_FIX" rev-parse --short=9 HEAD) || fail "no git tree at RR_TREE_FIX"
af_head=$(git -C "$RR_TREE_AFTER" rev-parse --short=9 HEAD) || fail "no git tree at RR_TREE_AFTER"
[ "$af_head" = "$AFTER_SHA" ] || fail "after tree is at $af_head, expected $AFTER_SHA"
git -C "$RR_TREE_FIX" merge-base --is-ancestor "$REVIEW_FIX" HEAD || fail "fix tree does not contain $REVIEW_FIX"
git -C "$RR_TREE_FIX" merge-base --is-ancestor "$AFTER_SHA" HEAD || fail "fix tree does not contain $AFTER_SHA"
git -C "$RR_TREE_FIX" diff --quiet "$FIX_CODE" HEAD -- rl_engine csrc setup.py build_tools pyproject.toml \
  || fail "fix tree code differs from $FIX_CODE"
for t in "$RR_TREE_FIX" "$RR_TREE_AFTER"; do
  [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] || fail "$t has local changes"
done
{ echo "fix tree: $fx_head (code = $FIX_CODE)"; echo "after tree: $af_head";
  echo "fix vs after, code files changed:"; git -C "$RR_TREE_FIX" diff --stat "$AFTER_SHA" HEAD -- rl_engine csrc | tail -1; } >> "$C"

for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH PYTHONPATH RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES
export KERNEL_ALIGN_DET_GEMM_SM90=1
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c >> "$C"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cc", torch.cuda.get_device_capability())' >> "$C" 2>&1
python -c 'import vllm; print("vllm", vllm.__version__)' >> "$C" 2>&1
command -v ninja >/dev/null && echo "ninja: yes" >> "$C" || echo "ninja: no (slow build)" >> "$C"
echo "KERNEL_ALIGN_DET_GEMM_SM90=$KERNEL_ALIGN_DET_GEMM_SM90 KERNEL_ALIGN_FORCE_SM90=${KERNEL_ALIGN_FORCE_SM90:-unset}" >> "$C"

for pair in "fix:$RR_TREE_FIX:$fx_head" "after:$RR_TREE_AFTER:$af_head"; do
  name=${pair%%:*}; rest=${pair#*:}; tree=${rest%%:*}; head=${rest#*:}
  if [ -f "$tree/RLK_TREE_ID" ] && [ "$(cat "$tree/RLK_TREE_ID")" = "$name $head" ] && ls "$tree"/rl_engine/_C*.so >/dev/null 2>&1 \
     && (cd "$B" && PYTHONPATH="$tree" python -c "import rl_engine._C as c; assert c.det_gemm_sm90_compiled()") >/dev/null 2>&1; then
    echo "$name: reusing the existing build" >> "$C"; continue   # e.g. the round-1/2 after tree, if still there
  fi
  cd "$tree" || fail "cd $name tree"
  t0=$SECONDS
  MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$B/build-$name.log" 2>&1 || fail "build_ext failed ($name)"
  echo "$name build seconds: $((SECONDS - t0))" >> "$C"
  ls rl_engine/_C*.so >/dev/null 2>&1 || fail "no rl_engine/_C*.so after the $name build"
  echo "$name $head" > "$tree/RLK_TREE_ID"
done
for t in "$RR_TREE_FIX" "$RR_TREE_AFTER"; do
  (cd "$B" && PYTHONPATH="$t" python -c '
import pathlib, hashlib, rl_engine, rl_engine._C as c
root = pathlib.Path(rl_engine.__file__).resolve().parents[1]
coll = (root / "rl_engine/distributed/algorithms/collectives.py").read_text()
eager = (root / "rl_engine/utils/eager_dispatch.py").read_text()
print((root / "RLK_TREE_ID").read_text().strip(), "_C sha256", hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()[:16],
      "round1_fast_path", "def forward_packed_with_lse" in (root / "rl_engine/backends/cuda/attention/strict_runtime.py").read_text(),
      "task22_python", "TWO_SHOT_MIN_BYTES_ENV" in coll,
      "task22_c_ext", hasattr(c, "deterministic_collective_two_shot_min_bytes"),
      "review_fix", "def register_dispatch_transparent_type" in eager,
      "det_gemm_sm90", bool(getattr(c, "det_gemm_sm90_compiled", lambda: False)()))
') >> "$C" 2>&1 || fail "import check failed for $t"
done
grep -q "^fix .*round1_fast_path True task22_python True task22_c_ext True review_fix True det_gemm_sm90 True$" "$C" || fail "fix tree import check"
grep -q "^after .*round1_fast_path True task22_python True task22_c_ext True review_fix False det_gemm_sm90 True$" "$C" || fail "after tree import check"
echo "BUILD OK" >> "$C"
