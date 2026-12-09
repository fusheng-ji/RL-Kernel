# H100 handoff: #872 task 25, P3a round 2: overhead source and the cached-algorithm cuBLASLt path (2026-12-09)

Supersedes `handoff/h100-rfc872-t25-p3a-20261209` (`7596c809b`). Run this one instead; it has every stage of that
handoff plus the new path, and a fixed benchmark.

## Why

RL-Align/RL-Kernel#872 task 25. On H100 the per-expert `det_gemm` `cublaslt_nosplitk` loop takes 46 ms per
Qwen3-30B-A3B-shaped MoE layer at 1,024 tokens, while plain `torch.mm` takes 20 ms and gives the same bits (round 2,
results `9ec6ab8f4`). That is about 50 µs extra per GEMM call. Plan step P3a removes overhead without changing bits.

New since `7596c809b`:
- `rl_engine._C.det_gemm_cublaslt_cached(a, weight, out=None)` (commit `4503c808a`) issues the same cuBLASLt call
  torch makes for `torch.mm(a, weight.t())` under the cuBLASLt preference, but caches the descriptors and the
  heuristic's algorithm per (device, shape, operand alignment, reduction mask, workspace). torch builds five
  descriptors and runs `cublasLtMatmulAlgoGetHeuristic` on every call. `det_gemm_linear` uses the cached op only
  with `RL_KERNEL_DET_GEMM_LT_CACHE=1`; the backend id stays `rlkernel.det_gemm.cublaslt_nosplitk.v1`.
- B200 (torch 2.13): bit-identical to `torch.mm` on every tested shape, alignment, `out=` and reduction setting
  (19/19 GPU tests; benchmark digests 10/10 equal), about 2 µs less host time per call.
- The benchmark now uses the same operands for every path (`1df420bf6`), so bit digests compare across paths.
  In `7596c809b` they did not.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit (task branch: round-2 code `ee9f1aa37` + wrapper
trim `568cefe32`, benchmark `63f963abd`, cached op `4503c808a`, benchmark fix `1df420bf6`).

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env; unit + GPU tests | 1 H100 | 15 min |
| **H1** | benchmark, contract env: `mm`, `mm_lt`, `lt_cached`, `det` | GPU 0 | 5 min |
| **H2** | benchmark, default env: `mm`, `mm_lt`, `lt_cached` | GPU 1 | 5 min |
| **H3** | probe, `det` `cublaslt_nosplitk` (torch.mm path), dump, timing curve | GPU 0 | 10 min |
| **H4** | probe, `torch`, contract env, timing curve (recorded) | GPU 1 | 10 min |
| **H5** | probe, `det` `cublaslt_nosplitk` with `RL_KERNEL_DET_GEMM_LT_CACHE=1`, compare to H3's dump, timing curve | GPU 0 | 10 min |

Order: T0; H1 ∥ H2; H3 ∥ H4; then H5 (reads H3's dump). Two GPUs of one H100 node, about 35 minutes in total.

**Gates:**
- T0: `_C` comes from `<RLK>`, `det_gemm_sm90_compiled` is `True`, `hasattr(_C, 'det_gemm_cublaslt_cached')` is
  `True`; tests: `49 passed`.
- H1: for every shape, the `lt_cached` bit digest equals the `mm_lt` digest (same operands, same process).
- H3 and H5: `verdict.pass` is `true` with `environment.det_gemm_backend`
  `rlkernel.det_gemm.cublaslt_nosplitk.v1`; H5's log route line ends with `lt_cache=on`.
- H5: `cross_backend.batch.bitwise` and `cross_backend.probe.bitwise` are both `true` (cached path = torch.mm
  path, bit for bit).
- Everything else is recorded: per-call `wall_us`, `host_us`, `gpu_us`, kernel names, probe timings.

**Reading the result:**
- H1 `mm_lt` `host_us` far above `mm`, and `lt_cached` close to `mm`: the cost was torch's per-call cuBLASLt setup
  and the cache removes it. H5 vs H3 timing shows the per-layer gain.
- `gpu_us` close to `wall_us` for `mm_lt` and `lt_cached`: the no-split-K kernel itself is the cost; P3a cannot
  recover it.

**Fallback:**
- If the build fails, or `_C` lacks `det_gemm_cublaslt_cached`: run H2 and H4 (the benchmark records a setup error
  for `lt_cached`, so drop that path: `--paths mm,mm_lt`), skip H1, H3 and H5, and say so.
- If H5 fails its gates, keep the logs; H1 to H4 still answer the overhead question.

## Rules

These are the same as for the other handoffs:
- Start with a clean tree and idle GPUs, and leave the tree clean.
- Set no NCCL variables and install nothing.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-p3a2-results-20261209`. Do not push the `.pt` dump
  (about 130 MB); delete it after H5.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-p3a2-20261209
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/rfc872-t25-p3a2-20261209/README.md > <OUT>/README-t25-p3a2.md
mkdir -p <OUT>/T0 <OUT>/H1 <OUT>/H2 <OUT>/H3 <OUT>/H4 <OUT>/H5
```

## T0: build, env, tests

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/T0/build.log 2>&1
python -c "import torch, os; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), os.path.basename(_C.__file__), os.path.realpath(_C.__file__).startswith(os.path.realpath('.')), getattr(_C, 'det_gemm_sm90_compiled', lambda: False)(), hasattr(_C, 'det_gemm_cublaslt_cached'))" > <OUT>/T0/env.txt
PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider tests/contracts/test_moe_hybrid_contract.py \
  tests/validation/common/test_moe_comparison.py tests/backends/cuda/test_det_gemm_dispatch_overhead.py \
  tests/backends/cuda/test_det_gemm_cublaslt_cached.py > <OUT>/T0/tests.txt 2>&1
```

**Expected:** `env.txt` ends with `True True True`, and `tests.txt` reports `49 passed`.

## H1 ∥ H2, then H3 ∥ H4, then H5

```bash
cd <RLK>
export PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD)
LT="CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1"
B=scripts/bench_det_gemm_overhead.py
P=scripts/check_moe_g7_probe.py
TT=1,16,64,256,1024,8192,32768
env CUDA_VISIBLE_DEVICES=0 $LT RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk \
  python $B --paths mm,mm_lt,lt_cached,det --out <OUT>/H1/bench-contract.json > <OUT>/H1/bench-contract.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 python $B --paths mm,mm_lt,lt_cached \
  --out <OUT>/H2/bench-default.json > <OUT>/H2/bench-default.log 2>&1 &
wait
env CUDA_VISIBLE_DEVICES=0 $LT RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk \
  python $P --experts det --dump <OUT>/H3/det.pt --timing-tokens $TT \
  --out <OUT>/H3/det-cublaslt.json > <OUT>/H3/det-cublaslt.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 $LT python $P --experts torch --timing-tokens $TT \
  --out <OUT>/H4/torch-contract-env.json > <OUT>/H4/torch-contract-env.log 2>&1 &
wait
env CUDA_VISIBLE_DEVICES=0 $LT RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk RL_KERNEL_DET_GEMM_LT_CACHE=1 \
  python $P --experts det --compare-dump <OUT>/H3/det.pt --timing-tokens $TT \
  --out <OUT>/H5/det-cublaslt-ltcache.json > <OUT>/H5/det-cublaslt-ltcache.log 2>&1
rm -f <OUT>/H3/det.pt
for f in <OUT>/H*/*.log; do echo "$f: $(tail -1 $f)"; done > <OUT>/exits.txt
```

**Expected:** H1 and H2 print one line per (path, shape); H3 and H5 print `"pass": true`; H4 exits 0 with
`pass: null`.

## Results

Push `<OUT>` (JSON, logs, `env.txt`, `tests.txt`, `exits.txt`; no `.pt`) to
`handoff/h100-rfc872-t25-p3a2-results-20261209`. Add a `RESULTS.md` with:
- H1 and H2: per path, `wall_us`, `host_us`, `gpu_us` per shape, the kernel names, and whether the `lt_cached` and
  `mm_lt` digests are equal for every shape;
- H3, H4, H5: `verdict`, H5 `cross_backend` (`bitwise`, `mismatched_elements`), and `timing_ms` medians at every
  token count next to round 2 (det 3.3 / 33.3 / 45.7 / 46.1 / 46.3 / 47.8 / 53.6 ms; torch 1.6 / 14.7 / 19.9 /
  20.1 / 20.4 / 22.0 / 27.7 ms).
