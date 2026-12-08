#!/bin/bash
# M3 (1 idle GPU): timings vs torch._grouped_mm, SGLang grouped_gemm_triton and
# (if M0 built it) the scalar _C path.  Needs SGL=<path to the pinned SGLang file>.
STAGE=M3
source "$(dirname "$0")/common.sh"
check_code > "$OUT/code_check.txt"; grep -q CODE_OK "$OUT/code_check.txt" || { cat "$OUT/code_check.txt"; finish stopped; exit 93; }
: "${SGL:?set SGL=<WORK>/inputs/sglang_inkling_moe.py (see README, P)}"
echo "e958f503548dc57d48cbdcae0cdf02f9bcbdf788c79c24448294d6d56e945686  $SGL" | sha256sum -c - > "$OUT/sglang_sha.txt" 2>&1 || { cat "$OUT/sglang_sha.txt"; finish stopped; exit 95; }
gpu_idle || { echo "GPU not idle: not a result, rerun with a new TAG on an idle GPU"; finish stopped; exit 96; }
UUID=$("$PY" -c "import torch; print('GPU-' + str(torch.cuda.get_device_properties(0).uuid))")
nvidia-smi -i "$UUID" --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv > "$OUT/gpu_before.txt"
"$PY" -m benchmarks.operators.moe.benchmark_inkling2_moe --iters 20 --sglang-moe-file "$SGL" \
  --scalar-max-tokens "${SCALAR_MAX_TOKENS:-4096}" --out "$OUT/bench.json" > "$OUT/bench.txt" 2>&1
echo "bench rc=$?"
nvidia-smi -i "$UUID" --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv > "$OUT/gpu_after.txt"
UUID=$("$PY" -c "import torch; print('GPU-' + str(torch.cuda.get_device_properties(0).uuid))")
nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader | grep -c . > "$OUT/compute_procs_after.txt"
"$PY" "$THIS_DIR/scripts/bench_table.py" "$OUT/bench.json" "$THIS_DIR/reference/b200-bench.json" > "$OUT/bench_table.md"
cat "$OUT/bench_table.md"
for size in train decode; do
  if [ $size = train ]; then ARGS="--tokens 4096 16384 --lm-head-tokens 1024 --iters 10"; else ARGS="--tokens 1 16 256 --lm-head-tokens 64 --iters 20"; fi
  "$PY" -m benchmarks.operators.gemm.benchmark_inkling2_fast_linear $ARGS --out "$OUT/dense_$size.jsonl" > "$OUT/dense_$size.txt" 2>&1
  echo "dense_$size rc=$?"
  "$PY" "$THIS_DIR/scripts/dense_table.py" "$OUT/dense_$size.jsonl" "$THIS_DIR/reference/b200-dense-$size.jsonl" > "$OUT/dense_${size}_table.md"
done
# Reuse path vs every GEMM on the Triton kernels: speed, peak memory, and the
# bit checks behind it (one-group batch invariance, dense dW, hot expert).
"$PY" -m benchmarks.operators.moe.reuse_vs_triton_inkling2 --out "$OUT/reuse.jsonl" > "$OUT/reuse.txt" 2>&1
echo "reuse rc=$?"
# r3: dense layers, shipped vs forced torch._grouped_mm vs forced Triton
# (eager autograd and CUDA-graph GPU time).
"$PY" "$THIS_DIR/scripts/dense_paths.py" time --out "$OUT/dense_paths.jsonl" > "$OUT/dense_paths.txt" 2>&1
echo "dense_paths rc=$?"; grep '^|' "$OUT/dense_paths.txt" > "$OUT/dense_paths_table.md"
finish
