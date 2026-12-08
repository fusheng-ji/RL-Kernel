# H100 handoff: #872 task 25, G7 expert-GEMM probe on one MoE layer (2026-12-08)

## Why

RL-Align/RL-Kernel#872 task 25 (hybrid attention / MoE and R3). The G7 contract requires the expert GEMM to be
deterministic and **row-invariant**: a token's expert output must not depend on how many tokens its expert received
or on their order, because training and rollout hand each expert different row counts. The candidate strict
expert GEMM is RL-Kernel's `det_gemm` applied per expert. Both of its backends (`sm90` kernel, `cublaslt_nosplitk`)
are SM90 only, so B200 cannot qualify them.

`scripts/check_moe_g7_probe.py` builds one Qwen3-30B-A3B-shaped MoE layer (H 2048, FFN 768, 128 experts, top-8)
with synthetic BF16 weights. No checkpoint is loaded and no large host memory is needed (about 6 GB RSS). For one
expert backend, it checks:

- **run_to_run**: the same 4,096-token batch is computed twice and compared bitwise;
- **row_invariance**: 64 probe tokens are computed alone, appended to a 4,096-token batch, and reversed inside a
  16,448-token batch. Their per-(token, slot) expert outputs and the ordered FP32 combine must not change. Probe
  routes are identical by construction, so only the expert row counts and positions change;
- **native_train_vs_rollout** (`--stage-report`, recorded only): a training-like path (FP32 router logits, unordered
  BF16 `index_add_` combine) against a rollout-like path (BF16 router logits, vLLM `fused_topk`), compared stage by
  stage (route, gate, expert, combine);
- **timing_ms**: the median layer forward (experts plus ordered combine) at 1,024, 8,192 and 32,768 tokens.

Only `--experts det` is gated (`verdict.pass`). It fails closed (exit 2, `pass: false`) when the SM90 GEMM is
missing.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit (task branch, areal-dev `632357659` + two
commits: contracts/metrics and this probe). **Scripts:** `scripts/check_moe_g7_probe.py` and the two test files
below, nothing else.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env; unit tests | node-a, 1 GPU | 25 min |
| **T1** | `--experts det`, backend `sm90` | node-a GPU 0 | 15 min |
| **T2** | `--experts det`, backend `cublaslt_nosplitk` | node-a GPU 1 | 15 min |
| **T3** | `--experts torch --stage-report` (recorded) | node-a GPU 2 | 10 min |
| **T4** | `--experts vllm --stage-report` (recorded; needs vLLM in the env) | node-a GPU 3 | 10 min |

Order: T0, then T1 to T4 in parallel (one GPU each). Only node-a is needed; node-b stays free for other work.
Total is about 40 minutes.

**Gates:**
- T0: `_C` comes from `<RLK>` and `det_gemm_sm90_compiled` is `True`. 30 tests pass.
- T1 and T2: `verdict.pass` is `true`, which means every check is bitwise.
- T3 and T4 are recorded. Their row-invariance results are findings, not failures.

## Rules

These are the same as for the other handoffs:
- Start with a clean tree and idle GPUs, and leave the tree clean.
- Set no NCCL variables and install nothing.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-g7-results-20261208`.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids or GPU UUIDs in
  anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-g7-20261208
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/rfc872-t25-g7-20261208/README.md > <OUT>/README-t25-g7.md
mkdir -p <OUT>/T0 <OUT>/T1 <OUT>/T2 <OUT>/T3 <OUT>/T4
```

## T0: build, env, tests

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/T0/build.log 2>&1
python -c "import torch, os; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), os.path.basename(_C.__file__), os.path.realpath(_C.__file__).startswith(os.path.realpath('.')), getattr(_C, 'det_gemm_sm90_compiled', lambda: False)())" > <OUT>/T0/env.txt
PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider \
  tests/contracts/test_moe_hybrid_contract.py tests/validation/common/test_moe_comparison.py > <OUT>/T0/tests.txt 2>&1
```

**Expected:** `env.txt` ends with `True True`, and `tests.txt` reports `30 passed`.

## T1 to T4 (parallel, one GPU each)

```bash
cd <RLK>
export PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD)
CUDA_VISIBLE_DEVICES=0 RL_KERNEL_DET_GEMM_BACKEND=sm90 \
  python scripts/check_moe_g7_probe.py --experts det --out <OUT>/T1/det-sm90.json > <OUT>/T1/det-sm90.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 \
  python scripts/check_moe_g7_probe.py --experts det --out <OUT>/T2/det-cublaslt.json > <OUT>/T2/det-cublaslt.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python scripts/check_moe_g7_probe.py --experts torch --stage-report \
  --out <OUT>/T3/torch.json > <OUT>/T3/torch.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python scripts/check_moe_g7_probe.py --experts vllm --stage-report \
  --out <OUT>/T4/vllm.json > <OUT>/T4/vllm.log 2>&1 &
wait
for f in <OUT>/T*/*.log; do echo "$f: $(tail -1 $f)"; done > <OUT>/exits.txt
```

**Expected:**
- T1 and T2 print `"pass": true`. `environment.det_gemm_backend` is `rlkernel.det_gemm.sm90.v1` for T1 and
  `rlkernel.det_gemm.cublaslt_nosplitk.v1` for T2.
- If T1 or T2 runs out of memory at 32,768 timing tokens, rerun it with `--timing-tokens 1024,8192` into
  `<OUT>/T1b` or `<OUT>/T2b` and say so.
- T3 and T4 exit 0 with `pass: null`. If vLLM is missing, T4 writes an `error` line; report it and do not install
  anything.

**B200 dry run (this commit, 2026-12-08):**
- torch and vllm: all row-invariance and run-to-run checks are bitwise.
- Stage report: 38 of 1,024 tokens change route (BF16 vs FP32 router logits). The remaining 986 differ first at
  the gate.
- Timing medians at 1,024 / 8,192 / 32,768 tokens: torch 9.2 / 10.1 / 15.3 ms; vllm 2.2 / 4.4 / 9.6 ms.
- det fails closed off SM90, as designed (exit 2).

## Results

Push `<OUT>` (the JSON reports, logs, `env.txt`, `tests.txt` and `exits.txt`) to
`handoff/h100-rfc872-t25-g7-results-20261208`. Add a `RESULTS.md` table with these columns:
- stage;
- backend id;
- `verdict.pass`;
- each check;
- `timing_ms` medians;
- for T3 and T4, `native_train_vs_rollout.first_stage_counts`.
