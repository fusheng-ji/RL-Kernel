# H100 handoff: #872 task 25, P3a round 3: the cached cuBLASLt path for the backward GEMMs (2026-12-09)

Runs after `handoff/h100-rfc872-t25-p3a2-20261209` (`c2dd7320a`), which covers the forward only. This one is
self-contained and does not need P3a2's results.

## Why

RL-Align/RL-Kernel#872 task 25, plan step P3a: remove per-call overhead of the strict `cublaslt_nosplitk` GEMM
without changing bits. P3a2 tests the forward `X @ W.T`. Training also runs the input gradient `dY @ W` and the
weight gradient `dY.T @ X` per expert, so they get the same treatment here.

New since `c2dd7320a`:
- `rl_engine._C.det_gemm_cublaslt_cached_mm(mat1, mat2, out=None)` (commit `182cf3bf0`) mirrors torch's
  `cublasCommonArgs` and `_cublasAdjustLdLevel3` for any dense `mat1 @ mat2`, so it issues the same cuBLASLt call as
  `torch.mm` (transposes, leading dimensions, descriptors, preference, heuristic) with the algorithm cached per
  problem. With `RL_KERNEL_DET_GEMM_LT_CACHE=1`, `det_gemm_linear`, `det_gemm_linear_input_gradient` and
  `det_gemm_linear_weight_gradient` use it for `cublaslt_nosplitk`. The backend id stays
  `rlkernel.det_gemm.cublaslt_nosplitk.v1`.
- B200 (torch 2.13): forward, input and weight gradients bit-identical to `torch.mm` (34 GPU tests: expert
  shapes, size-1 dimensions, all four dense layouts, misaligned operands, both BF16 reduction settings); benchmark
  digests 10/10 per op.
- The benchmark has `--op fwd|dgrad|wgrad` and a `det_cached` path (`311aef755`).
- Not tested anywhere yet: the SM90-only test that runs `_DetLinearFn` forward and backward with the cache off and
  on and compares the bits. That is gate T0b.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit (task branch: P3a2 code `1df420bf6` + backward
path `182cf3bf0` + benchmark `311aef755`).

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env; unit + GPU tests | 1 H100 | 15 min |
| **T0b** | autograd test in the `cublaslt_nosplitk` process env | 1 H100 | 3 min |
| **H1** | benchmark `--op fwd`, contract env, paths `mm,mm_lt,lt_cached,det,det_cached` | GPU 0 | 8 min |
| **H2** | benchmark `--op dgrad`, same | GPU 1 | 8 min |
| **H3** | benchmark `--op wgrad`, same | GPU 0 | 8 min |

Order: T0, T0b; H1 ∥ H2; then H3. Two GPUs of one H100 node, about 30 minutes in total.

**Gates:**
- T0: `_C` comes from `<RLK>`, `det_gemm_sm90_compiled` is `True`, `hasattr(_C, 'det_gemm_cublaslt_cached_mm')`
  is `True` (`env.txt` ends with `True True True`); tests: `64 passed, 1 skipped` (the skip is T0b's test, which
  needs the process env).
- T0b: `1 passed`. Forward, input gradient and weight gradient through `_DetLinearFn` are bit-identical with
  `RL_KERNEL_DET_GEMM_LT_CACHE` 0 and 1, and the cached run uses the cached op three times.
- H1, H2, H3, for every shape: the `lt_cached` digest equals `mm_lt`, and the `det_cached` digest equals `det`.
  (`det` configures split-K-off reductions, so `det` may differ from `mm_lt`; record it, do not gate on it.)
- Everything else is recorded: per-call `wall_us`, `host_us`, `gpu_us` and kernel names per path.

**Reading the result:**
- Per op, `det_cached` `host_us` and `wall_us` against `det`: the per-call cost the cache removes in each of the
  three training GEMMs.
- `gpu_us` close to `wall_us` for `det_cached`: the kernel is the cost for that op; only P3b can help.

**Fallback:**
- If the build fails, or `_C` lacks `det_gemm_cublaslt_cached_mm`: run H1 to H3 with `--paths mm,mm_lt,det`, skip
  T0b, and say so.
- If T0b fails, keep its log and still run H1 to H3.

## Rules

These are the same as for the other handoffs:
- Start with a clean tree and idle GPUs, and leave the tree clean.
- Set no NCCL variables and install nothing.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-p3a3-results-20261209`.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-p3a3-20261209
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/rfc872-t25-p3a3-20261209/README.md > <OUT>/README-t25-p3a3.md
mkdir -p <OUT>/T0 <OUT>/H1 <OUT>/H2 <OUT>/H3
```

## T0 and T0b: build, env, tests

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/T0/build.log 2>&1
python -c "import torch, os; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), os.path.basename(_C.__file__), os.path.realpath(_C.__file__).startswith(os.path.realpath('.')), getattr(_C, 'det_gemm_sm90_compiled', lambda: False)(), hasattr(_C, 'det_gemm_cublaslt_cached_mm'))" > <OUT>/T0/env.txt
PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider tests/contracts/test_moe_hybrid_contract.py \
  tests/validation/common/test_moe_comparison.py tests/backends/cuda/test_det_gemm_dispatch_overhead.py \
  tests/backends/cuda/test_det_gemm_cublaslt_cached.py > <OUT>/T0/tests.txt 2>&1
env CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider \
  tests/backends/cuda/test_det_gemm_cublaslt_cached.py -k autograd > <OUT>/T0/tests-autograd.txt 2>&1
```

**Expected:** `env.txt` ends with `True True True`; `tests.txt` reports `64 passed, 1 skipped`;
`tests-autograd.txt` reports `1 passed`.

## H1 ∥ H2, then H3

```bash
cd <RLK>
export PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD)
LT="CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk"
B="scripts/bench_det_gemm_overhead.py --paths mm,mm_lt,lt_cached,det,det_cached"
env CUDA_VISIBLE_DEVICES=0 $LT python $B --op fwd --out <OUT>/H1/bench-fwd.json > <OUT>/H1/bench-fwd.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 $LT python $B --op dgrad --out <OUT>/H2/bench-dgrad.json > <OUT>/H2/bench-dgrad.log 2>&1 &
wait
env CUDA_VISIBLE_DEVICES=0 $LT python $B --op wgrad --out <OUT>/H3/bench-wgrad.json > <OUT>/H3/bench-wgrad.log 2>&1
for f in <OUT>/H*/*.log; do echo "$f: $(tail -1 $f)"; done > <OUT>/exits.txt
```

**Expected:** each log prints one line per (path, shape), with no `error` line.

## Results

Push `<OUT>` (JSON, logs, `env.txt`, `tests*.txt`, `exits.txt`) to
`handoff/h100-rfc872-t25-p3a3-results-20261209`. Add a `RESULTS.md` with, per op:
- per path, `wall_us`, `host_us` and `gpu_us` per shape, and the kernel names;
- whether `lt_cached` = `mm_lt` and `det_cached` = `det` digests for every shape, and whether `det` = `mm_lt`;
- the T0 and T0b test lines.
