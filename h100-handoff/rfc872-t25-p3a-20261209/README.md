# H100 handoff: #872 task 25, P3a: where the strict expert-GEMM loop spends its time (2026-12-09)

## Why

RL-Align/RL-Kernel#872 task 25. Round 2 (results `9ec6ab8f4`) timed one Qwen3-30B-A3B-shaped MoE layer on H100: the
per-expert `det_gemm` `cublaslt_nosplitk` loop takes 46 ms per layer at 1,024 tokens, while the same loop with
plain `torch.mm` takes 20 ms **and gives the same bits**. That is about 50 µs extra per GEMM call (about 256 calls
per layer). Plan step P3a is to remove that overhead without changing bits.

Measured so far, off H100:
- Python wrapper overhead was 3.3 µs per call; commit `568cefe32` cuts it to 0.46 µs. That explains under 1 ms of
  the 26 ms gap.
- On B200, `torch.mm` costs about 11 µs per small GEMM call under both default cuBLAS and cuBLASLt (host-bound;
  cuBLASLt adds 0.4 µs), so the gap does not reproduce off Hopper.

So the remaining ~45 µs per call is H100-specific: most likely host time in torch's cuBLASLt path (per-call
algorithm heuristic) or a slower no-split-K kernel. This run tells which, and confirms the trimmed wrapper still
passes the strict probe.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit (task branch, round-2 code `ee9f1aa37` + two
commits: wrapper trim `568cefe32`, benchmark `63f963abd`). **Scripts:** `scripts/bench_det_gemm_overhead.py`,
`scripts/check_moe_g7_probe.py`, and the test files below.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env; unit tests | 1 H100 | 15 min |
| **H1** | benchmark under the cuBLASLt contract env: `mm`, `mm_lt`, `det` | GPU 0 | 5 min |
| **H2** | benchmark under the default env: `mm`, `mm_lt` | GPU 1 | 5 min |
| **H3** | probe, `det` `cublaslt_nosplitk`, timing curve (trimmed wrapper) | GPU 0 | 10 min |
| **H4** | probe, `torch`, under the contract env, timing curve (recorded) | GPU 1 | 10 min |

Order: T0; then H1 and H2 in parallel; then H3 and H4 in parallel. Two GPUs of one H100 node, about 25 minutes
in total.

**Gates:**
- T0: `_C` comes from `<RLK>` and `det_gemm_sm90_compiled` is `True`; tests pass (33).
- H3: `verdict.pass` is `true` with `environment.det_gemm_backend` `rlkernel.det_gemm.cublaslt_nosplitk.v1`.
- H1: for every shape, the `det` bit digest equals the `mm_lt` digest (same call, same process).
- Everything else is recorded: per-call `wall_us`, `host_us`, `gpu_us` and kernel names, and the probe timings.

**Reading the result:**
- `det` and `mm_lt` `host_us` far above `mm` `host_us` in H1: the cost is torch's cuBLASLt dispatch.
- `gpu_us` close to `wall_us` and larger for `mm_lt` or `det`: the no-split-K kernel itself is slower.
- H4 vs H3 timing: separates the contract env from the cuBLASLt preference.

**Fallback:** if the build fails, still run H1 (it records a `det` error and keeps `mm`, `mm_lt`), H2 and H4; skip
H3 and say so. If a stage fails, keep its log and carry on with the others.

## Rules

These are the same as for the other handoffs:
- Start with a clean tree and idle GPUs, and leave the tree clean.
- Set no NCCL variables and install nothing.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-p3a-results-20261209`.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-p3a-20261209
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/rfc872-t25-p3a-20261209/README.md > <OUT>/README-t25-p3a.md
mkdir -p <OUT>/T0 <OUT>/H1 <OUT>/H2 <OUT>/H3 <OUT>/H4
```

## T0: build, env, tests

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/T0/build.log 2>&1
python -c "import torch, os; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), os.path.basename(_C.__file__), os.path.realpath(_C.__file__).startswith(os.path.realpath('.')), getattr(_C, 'det_gemm_sm90_compiled', lambda: False)())" > <OUT>/T0/env.txt
PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider tests/contracts/test_moe_hybrid_contract.py \
  tests/validation/common/test_moe_comparison.py tests/backends/cuda/test_det_gemm_dispatch_overhead.py \
  > <OUT>/T0/tests.txt 2>&1
```

**Expected:** `env.txt` ends with `True True`, and `tests.txt` reports `33 passed`.

## H1, H2 (parallel), then H3, H4 (parallel)

```bash
cd <RLK>
export PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD)
LT="CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1"
env CUDA_VISIBLE_DEVICES=0 $LT RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk \
  python scripts/bench_det_gemm_overhead.py --paths mm,mm_lt,det --out <OUT>/H1/bench-contract.json \
  > <OUT>/H1/bench-contract.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 python scripts/bench_det_gemm_overhead.py --paths mm,mm_lt \
  --out <OUT>/H2/bench-default.json > <OUT>/H2/bench-default.log 2>&1 &
wait
TT=1,16,64,256,1024,8192,32768
env CUDA_VISIBLE_DEVICES=0 $LT RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk \
  python scripts/check_moe_g7_probe.py --experts det --timing-tokens $TT \
  --out <OUT>/H3/det-cublaslt.json > <OUT>/H3/det-cublaslt.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 $LT python scripts/check_moe_g7_probe.py --experts torch --timing-tokens $TT \
  --out <OUT>/H4/torch-contract-env.json > <OUT>/H4/torch-contract-env.log 2>&1 &
wait
for f in <OUT>/H*/*.log; do echo "$f: $(tail -1 $f)"; done > <OUT>/exits.txt
```

**Expected:** H1 and H2 print one line per (path, shape) with `wall`, `host`, `gpu` and a digest; H3 prints
`"pass": true`; H4 exits 0 with `pass: null`.

## Results

Push `<OUT>` (JSON, logs, `env.txt`, `tests.txt`, `exits.txt`) to `handoff/h100-rfc872-t25-p3a-results-20261209`.
Add a `RESULTS.md` with:
- H1 and H2: a table per path of `wall_us`, `host_us`, `gpu_us` per shape, plus the kernel names, and whether the
  H1 `det` and `mm_lt` digests are equal for every shape;
- H3 and H4: `verdict`, and `timing_ms` medians at every token count next to round 2 (A1 det 3.3 / 33.3 / 45.7 /
  46.1 / 46.3 / 47.8 / 53.6 ms; B3 torch 1.6 / 14.7 / 19.9 / 20.1 / 20.4 / 22.0 / 27.7 ms).
