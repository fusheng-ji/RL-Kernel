#!/usr/bin/env bash
# Round 3, tier 0: GPU checks of the #907 review fix on node-a (4 H100), before any AReaL run.
#   1. two-shot vs one-shot all-reduce test (TP 2 and 4), which now also checks the eager fast path's
#      contract on the real collective (same bits and version bump as the registered op);
#   2. the fast-path test and the vLLM-parameter test, against the bundle's vLLM;
#   3. the SM90 linear-wrapper tests;
#   4. rr_fastpath_sm90.py: every strict op's fast path vs torch.ops.rl_kernel.<op>, bitwise, plain and
#      vLLM weights, Qwen3-8B TP4 shapes (the SM90 GEMM and FFN kernels do not run on B200; they need
#      the KERNEL_ALIGN_DET_GEMM_SM90=1 build of rr_build_r3.sh and the cuBLASLt contract below);
#   5. recorded, not gated: host-overhead harness (stub kernels, --dispatch) and the vLLM-weight
#      per-call cost, fix and after trees, 1 GPU, 3 interleaved samples.
# Gate: 1-4 pass. usage (login shell): bash rr_gpu_checks_r3.sh JOB
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
  mkdir -p "$RR_OUT/gpu-checks-r3"
  srun --jobid="$J" --overlap -w "${N[0]}" --ntasks=1 -c "$CPN" -J rr_gpu_checks \
    bash "$D/rr_gpu_checks_r3.sh" --inner > "$RR_OUT/gpu-checks-r3/gpu-checks.log" 2>&1
  rc=$?; log "rr_gpu_checks_r3 exit=$rc (log: gpu-checks-r3/)"; exit $rc
fi
G=$RR_OUT/gpu-checks-r3
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES RL_KERNEL_DET_GEMM_BACKEND
# The no-split-K cuBLASLt contract, as launch.py sets it for the strict arms: the staging-FFN rows of
# rr_fastpath_sm90.py write through it, and it must be in the environment before the process starts.
export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
export PYTHONPATH="$RR_TREE_FIX"
cd "$RR_TREE_FIX" || exit 1
cat RLK_TREE_ID > "$G/tree.txt"
python -c "import rl_engine._C as c, os; print(os.path.realpath(c.__file__))" > "$G/c-ext.txt" 2>&1
rc=0
python -m pytest -q -p no:cacheprovider tests/distributed/collectives/test_deterministic_all_reduce_two_shot.py \
  > "$G/test-two-shot.log" 2>&1 || rc=1
python -m pytest -q -p no:cacheprovider tests/integrations/common/test_eager_custom_op_fast_path.py \
  tests/integrations/engines/rollout/vllm/test_vllm_eager_fast_path_parameters.py \
  > "$G/test-fast-path.log" 2>&1 || rc=1
python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_sm90_linear_wrappers.py \
  > "$G/test-sm90-linear.log" 2>&1 || rc=1
CUDA_VISIBLE_DEVICES=0 python "$D/rr_fastpath_sm90.py" "$G/fastpath-sm90.json" > "$G/fastpath-sm90.log" 2>&1 || rc=1
# A skipped vLLM-parameter test means the bundle has no vLLM on this path: fail, it is the point.
grep -qE "skipped" "$G/test-fast-path.log" && { echo "fast-path tests skipped some cases"; rc=1; }

# Recorded only.
H=benchmarks/integrations/benchmark_vllm_strict_host_overhead.py
mkdir -p "$G/host"
for i in 1 2 3; do
  for pair in "after:$RR_TREE_AFTER" "fix:$RR_TREE_FIX"; do n=${pair%%:*}; t=${pair#*:}
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$t" python "$t/$H" --iterations 100 --dispatch \
      --output "$G/host/$n-$i.json" > "$G/host/$n-$i.log" 2>&1 || echo "host $n $i failed (recorded only)"
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$t" python "$D/rr_vllm_weight_cost.py" "$G/host/vllm-weight-$n-$i.json" \
      > "$G/host/vllm-weight-$n-$i.log" 2>&1 || echo "vllm-weight $n $i failed (recorded only)"
  done
done
python - "$G/host" <<'PY' > "$G/host/summary.txt" 2>&1
import glob, json, statistics, sys
d = sys.argv[1]
for arm in ("after", "fix"):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/{arm}-[0-9].json"))]
    layer = [r.get("per_layer_host_us_median") for r in runs]
    print(arm, "per-layer host us", layer, "median", statistics.median(layer) if layer else None)
    for r in runs[:1]:
        print(arm, "dispatch", {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in (r.get("dispatch_us") or {}).items()})
    w = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/vllm-weight-{arm}-[0-9].json"))]
    for k in ("wrapper_plain_parameter", "wrapper_vllm_weight", "registered_op_vllm_weight"):
        print(arm, k, [round(x[k]["median_us"], 2) for x in w if k in x])
    print(arm, "vllm weight takes fast path", sorted({str(x.get("vllm_weight_takes_fast_path")) for x in w}))
PY
grep -h "passed\|failed" "$G"/test-*.log | tail -4
tail -1 "$G/fastpath-sm90.log"
cat "$G/host/summary.txt"
echo "gpu checks r3 rc=$rc"
exit $rc
