#!/bin/bash
# M3 (1 idle GPU): timings vs torch._grouped_mm, SGLang grouped_gemm_triton and
# (if M0 built it) the scalar _C path.  Needs SGL=<path to the pinned SGLang file>.
STAGE=M3
source "$(dirname "$0")/common.sh"
check_code > "$OUT/code_check.txt"; grep -q CODE_OK "$OUT/code_check.txt" || { cat "$OUT/code_check.txt"; finish stopped; exit 93; }
: "${SGL:?set SGL=<WORK>/inputs/sglang_inkling_moe.py (see README, P)}"
echo "e958f503548dc57d48cbdcae0cdf02f9bcbdf788c79c24448294d6d56e945686  $SGL" | sha256sum -c - > "$OUT/sglang_sha.txt" 2>&1 || { cat "$OUT/sglang_sha.txt"; finish stopped; exit 95; }
gpu_idle || { echo "GPU not idle: not a result, rerun with a new TAG on an idle GPU"; finish stopped; exit 96; }
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv > "$OUT/gpu_before.txt"
"$PY" -m benchmarks.operators.moe.benchmark_inkling2_moe --iters 20 --sglang-moe-file "$SGL" \
  --scalar-max-tokens "${SCALAR_MAX_TOKENS:-4096}" --out "$OUT/bench.json" > "$OUT/bench.txt" 2>&1
echo "bench rc=$?"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv > "$OUT/gpu_after.txt"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader | grep -c . > "$OUT/compute_procs_after.txt"
"$PY" "$THIS_DIR/scripts/bench_table.py" "$OUT/bench.json" "$THIS_DIR/reference/b200-bench.json" > "$OUT/bench_table.md"
cat "$OUT/bench_table.md"
finish
