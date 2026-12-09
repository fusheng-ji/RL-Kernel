# H100 handoff: #872 task 25, P4 strict MoE layer + vLLM binding, and the P3a own-handle fix (2026-12-09)

Independent of the earlier T25 handoffs; run in any slot.

## Why

RL-Align/RL-Kernel#872 task 25.

**P4.** One strict MoE layer, `strict_moe_forward`, is shared by training and rollout (commit `62734a587`):
- FP32 router projection under the cuBLASLt contract (D13), then `reference_route`, or `reference_gates` for
  R3-replayed ids;
- the grouped expert MLP (P3b backend, which gave the same bits as `cublaslt_nosplitk` on H100);
- `reference_combine`.

The vLLM binding replaces `Qwen3MoeSparseMoeBlock.forward` with the custom op `rl_kernel::strict_moe_rollout`.
The e2e check (`52ca570dd`) runs a tiny Qwen3-MoE in a real vLLM engine and recomputes every captured MoE block
call with the training-side function. On B200 (vLLM 0.30, router checks skipped as a dry run) all 32 calls were
bitwise. This run is the first with the SM90 router contract and with vLLM 0.19.1.

**P3a own-handle fix.** On torch 2.10–2.12, `CUBLAS_WORKSPACE_CONFIG` is re-parsed with a new `std::regex` on
every cuBLAS handle request, and the cuBLASLt handle getter is that same request. That cost ~60 µs per GEMM in
P3a round 2. The cached op now keeps its own cuBLASLt handle (pooled per thread and device) and its own workspace
(per device and stream), with the same size and algorithm, so the bits are unchanged. Commit `1b414ab0b`.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env; tests under the contract env | 1 H100 | 15 min |
| **P1** | vLLM e2e, eager, contract env: bound, generated, training recompute bitwise | GPU 0 | 10 min |
| **P2** | vLLM e2e, `torch.compile` + CUDA graphs, contract env | GPU 1 | 15 min |
| **P3** | vLLM e2e, eager, **without** the contract env (negative control: must refuse) | GPU 0 | 5 min |
| **O1** | per-call benchmark fwd / dgrad / wgrad: `mm`, `mm_lt`, `lt_cached`, `det`, `det_cached` | GPU 1 | 10 min |
| **O2** | G7 probe `det` `cublaslt_nosplitk` with the cache, timing curve | GPU 0 | 10 min |

Order: T0; then P1 ∥ P2; then P3 ∥ O1; then O2. Two GPUs of one H100 node, about 45 minutes in total.

**Gates:**
- T0: `_C` comes from `<RLK>`, `det_gemm_sm90_compiled` is `True` and the own-handle op is present (`env.txt` ends
  with `True True True`). `tests.txt` reports `47 passed, 1 deselected`: all 20 tests of `test_strict_moe.py`, including
  the SM90 layer row-invariance test and the custom-op eager / compiled / CUDA-graph test, and 27 of
  `test_det_gemm_cublaslt_cached.py`, including the side-stream, CUDA-graph and concurrent-thread tests. The
  deselected one is the autograd test, which runs on its own in T0b.
- T0b: `tests-autograd.txt` reports 1 passed.
- P1: `pass` is `true` (`bound_ok`, `generated_ok`, `recompute_ok`), and `provenance.router_contract` is
  `sm90_cublaslt`.
- P2: `bound_ok` and `generated_ok` are `true`.
- P3: exit non-zero, or `pass` false, with an error that names `CUBLAS_WORKSPACE_CONFIG`.
- O1, for each of fwd, dgrad and wgrad: `lt_cached` bits equal `mm_lt` and `det_cached` bits equal `det` on 10/10
  shapes.
- O2: `verdict.pass` is `true`.
- Recorded, not gated: P2 tokens vs P1 tokens, all timings (O1 µs per call next to P3a round 3: `mm_lt` ~79,
  `lt_cached` ~77, `det` ~82–86, `det_cached` ~80–85 µs; O2 vs round 2 H5 39.31 ms at 64 tokens).

**Fallback:**
- If the build fails, stop and report: every stage needs `_C`.
- If T0 tests fail, keep the log and still run P1 to O2.
- If P1 fails with a vLLM error, which is the first contact with 0.19.1, keep the log and run the rest.

## Rules

These are the same as for the other handoffs:
- Start with a clean tree and idle GPUs, and leave the tree clean.
- Set no NCCL variables and install nothing.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-p4-results-20261209`. Do not push the tiny model
  directory; delete it after P3.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-p4-20261209
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/rfc872-t25-p4-20261209/README.md > <OUT>/README-t25-p4.md
mkdir -p <OUT>/T0 <OUT>/P1 <OUT>/P2 <OUT>/P3 <OUT>/O1 <OUT>/O2
```

## T0: build, env, tests

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/T0/build.log 2>&1
python -c "import torch, os; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), os.path.basename(_C.__file__), os.path.realpath(_C.__file__).startswith(os.path.realpath('.')), getattr(_C, 'det_gemm_sm90_compiled', lambda: False)(), hasattr(_C, 'det_gemm_cublaslt_resources'))" > <OUT>/T0/env.txt
python -c "import vllm, transformers; print(vllm.__version__, transformers.__version__)" >> <OUT>/T0/env.txt
LT="CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1"
env $LT PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_strict_moe.py \
  tests/backends/cuda/test_det_gemm_cublaslt_cached.py -k "not autograd" > <OUT>/T0/tests.txt 2>&1
env $LT PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_det_gemm_cublaslt_cached.py \
  -k autograd > <OUT>/T0/tests-autograd.txt 2>&1
```

**Expected:** the first line of `env.txt` ends with `True True True`; the second line gives the vLLM version
(0.19.1); `tests.txt` reports `47 passed, 1 deselected` (20 + 27); `tests-autograd.txt` reports `1 passed`.

## P1 ∥ P2, then P3 ∥ O1, then O2

```bash
cd <RLK>
export PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) VLLM_ENABLE_V1_MULTIPROCESSING=0
LT="CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1"
V=scripts/check_vllm_strict_moe.py
M=<OUT>/tiny-qwen3-moe
python $V --make-model --model $M > <OUT>/P1/make.log 2>&1
env CUDA_VISIBLE_DEVICES=0 $LT python $V --model $M --mode eager --out <OUT>/P1/eager.json \
  > <OUT>/P1/eager.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 $LT python $V --model $M --mode compiled --out <OUT>/P2/compiled.json \
  > <OUT>/P2/compiled.log 2>&1 &
wait
(env CUDA_VISIBLE_DEVICES=0 python $V --model $M --mode eager --out <OUT>/P3/no-contract.json \
   > <OUT>/P3/no-contract.log 2>&1; echo "P3 exit=$?" > <OUT>/P3/exit.txt) &
(for OP in fwd dgrad wgrad; do
   env CUDA_VISIBLE_DEVICES=1 $LT RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk python scripts/bench_det_gemm_overhead.py \
     --op $OP --paths mm,mm_lt,lt_cached,det,det_cached --out <OUT>/O1/bench-$OP.json > <OUT>/O1/bench-$OP.log 2>&1
 done) &
wait
rm -rf $M
env CUDA_VISIBLE_DEVICES=0 $LT RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk RL_KERNEL_DET_GEMM_LT_CACHE=1 \
  python scripts/check_moe_g7_probe.py --experts det --timing-tokens 1,16,64,256,1024,8192,32768 \
  --out <OUT>/O2/det-ltcache.json > <OUT>/O2/det-ltcache.log 2>&1
for f in <OUT>/P*/*.log <OUT>/O*/*.log; do echo "$f: $(tail -1 $f)"; done > <OUT>/exits.txt
```

**Expected:** P1 prints `"pass": true`; P2 prints its mode and `pass`; P3 fails with the contract error; O1 prints
one line per path and shape; O2 prints `"pass": true`.

## Results

Push `<OUT>` (JSON, logs, `env.txt`, `tests*.txt`, `exits.txt`; no model directory) to
`handoff/h100-rfc872-t25-p4-results-20261209`. Add a `RESULTS.md` with:
- T0 test counts, and the vLLM and torch versions;
- P1: `bound_ok`, `generated_ok`, `recompute_ok`, `provenance`, and per layer `calls` / `bitwise` / `max_abs`;
- P2: `bound_ok`, `generated_ok`, and the number of prompts whose tokens equal P1's;
- P3: exit code and the error line;
- O1 per op: the wall / host / GPU µs table per path and shape, and the bit-equality counts (`lt_cached` vs
  `mm_lt`, `det_cached` vs `det`, `det` vs `mm`);
- O2: verdict and `timing_ms` medians, next to round 2 (H3 det 3.080 / 25.408 / 43.051 / 43.286 / 43.453 /
  44.921 / 50.805 ms; H5 det + cache 2.848 / 28.804 / 39.308 / 39.693 / 39.954 / 41.340 / 46.661 ms).
