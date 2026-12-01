#!/usr/bin/env bash
# Tier 0 of the task-22 A/B: GPU checks on node-a (4 H100) in the after tree, before any AReaL run.
#   1. two-shot vs one-shot all-reduce, bitwise, TP 2 and TP 4 (pytest; also vs a PyTorch fixed tree);
#   2. eager custom-op fast path (CPU-only test, run here once more on the H100 env);
#   3. all-reduce microbenchmark (one-shot / two-shot / NCCL all-reduce / NCCL RS+AG), TP 2 and TP 4.
# Gate: both test files pass and every benchmark row reports bitwise=True.
# usage (login shell): bash rr_gpu_checks.sh JOB
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
  mkdir -p "$RR_OUT/gpu-checks"
  srun --jobid="$J" --overlap -w "${N[0]}" --ntasks=1 -c "$CPN" -J rr_gpu_checks \
    bash "$D/rr_gpu_checks.sh" --inner > "$RR_OUT/gpu-checks/gpu-checks.log" 2>&1
  rc=$?; log "rr_gpu_checks exit=$rc (log: gpu-checks/)"; exit $rc
fi
G=$RR_OUT/gpu-checks
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
export PYTHONPATH="$RR_TREE_AFTER"
cd "$RR_TREE_AFTER" || exit 1
cat RLK_TREE_ID > "$G/tree.txt"
nvidia-smi topo -m > "$G/topo.txt" 2>&1
rc=0
python -m pytest -q -p no:cacheprovider tests/distributed/collectives/test_deterministic_all_reduce_two_shot.py \
  > "$G/test-two-shot.log" 2>&1 || rc=1
python -m pytest -q -p no:cacheprovider tests/integrations/common/test_eager_custom_op_fast_path.py \
  > "$G/test-fast-path.log" 2>&1 || rc=1
for n in 2 4; do
  python -m torch.distributed.run --standalone --nproc-per-node=$n \
    benchmarks/distributed/benchmark_deterministic_all_reduce.py \
    --size-bytes 524288 1048576 2097152 4194304 16777216 67108864 134217728 \
    --output "$G/bench-tp$n.json" > "$G/bench-tp$n.log" 2>&1 || rc=1
  grep -q "bitwise=False" "$G/bench-tp$n.log" && rc=1
done
grep -h "passed\|failed" "$G"/test-*.log | tail -2
grep -h "^\[w" "$G"/bench-tp*.log
echo "gpu checks rc=$rc"
exit $rc
