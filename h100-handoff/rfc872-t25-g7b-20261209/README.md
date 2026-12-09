# H100 handoff: #872 task 25, G7 probe round 2 (router, control, cross-backend bits, timing curve) (2026-12-09)

## Why

RL-Align/RL-Kernel#872 task 25 (hybrid attention / MoE and R3). Round 1
(`handoff/h100-rfc872-t25-g7-20261208`) passed every gate: `det_gemm` is deterministic and row-invariant per
expert with both backends. It left four questions that need no new kernel and no model checkpoint:

1. **G6 router.** With FP32 router logits on both sides, does vLLM's `fused_topk` give the same routes and the
   same gate bits as the G6 reference (stable descending sort, ties to the lowest expert id, left-to-right
   renormalization)? This decides whether strict G6 needs its own top-k or only FP32 logits on the rollout side.
2. **Probe validity.** Round 1's native torch and vLLM paths were also row-invariant at this shape, so round 1
   did not show that the probe catches a violation. A split-K negative control must be caught.
3. **Cross-backend bits.** Do `det_gemm` `sm90` and `cublaslt_nosplitk` give the same bits? Do torch and vLLM
   match them? (Recorded; only matters if backends are mixed in one run.)
4. **Grouped-kernel gap (B2/P3).** The per-expert `cublaslt_nosplitk` loop is launch-bound. The timing curve from
   1 to 32,768 tokens per layer, against torch and vLLM fused MoE, sizes what a grouped kernel must recover at
   decode and prefill sizes.

Same probe as round 1 (`scripts/check_moe_g7_probe.py`, one Qwen3-30B-A3B-shaped MoE layer, synthetic BF16
weights, about 6 GB host RSS), with three additions:
- `--experts splitk_control`: per-expert FP32 GEMM whose K reduction is split into 1, 2 or 4 chunks depending on
  the expert's row count. Its verdict passes only when the row-invariance checks **detect** the violation.
- `--router-check` (recorded): FP32 logits on both sides; reference route vs a Megatron-like torch top-k vs vLLM
  `fused_topk` on continuous logits and on tie-heavy logits (quarter steps in [-2, 2]); router-logit GEMM row
  invariance in FP32 and BF16.
- `--dump` / `--compare-dump` (recorded): save this run's expert outputs; compare against another run's dump.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit (task branch, areal-dev `632357659` + three
commits: contracts/metrics, probe, probe round 2). **Scripts:** `scripts/check_moe_g7_probe.py` and the two test
files below, nothing else.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env; unit tests | node-a, 1 GPU | 25 min |
| **A1** | `det` `cublaslt_nosplitk`, `--router-check`, dump, timing curve | node-a GPU 0 | 10 min |
| **A2** | `splitk_control` (negative control) | node-a GPU 1 | 10 min |
| **B1** | `det` `sm90`, compare to A1's dump, timing at 1,024 only | node-a GPU 0 | 10 min |
| **B2** | `vllm --router-check --stage-report`, compare to A1, timing curve | node-a GPU 1 | 10 min |
| **B3** | `torch`, compare to A1, timing curve | node-a GPU 2 | 10 min |

Order: T0; then A1 and A2 in parallel; then B1 to B3 in parallel (they read A1's dump). One node with at least
3 H100s; the 2×4 pair is not needed. Total about 45 minutes.

**Gates:**
- T0: `_C` comes from `<RLK>` and `det_gemm_sm90_compiled` is `True`. 30 tests pass.
- A1 and B1: `verdict.pass` is `true`; `environment.det_gemm_backend` is `rlkernel.det_gemm.cublaslt_nosplitk.v1`
  (A1) and `rlkernel.det_gemm.sm90.v1` (B1).
- A2: `verdict.pass` is `true` and `verdict.detected` is `true` (the probe caught the split-K control). A2 failing
  means the probe is blind; report it, it is the key result of this stage.
- `router_check`, `cross_backend`, `native_train_vs_rollout` and all timing are recorded findings, not gates.

**Fallback:**
- If the T0 build fails: still run A1, A2, B2 and B3 (`cublaslt_nosplitk` uses cuBLASLt through torch and needs
  no SM90 build); skip B1 and say so. If `_C` cannot be imported at all, stop and report.
- If vLLM is missing, B2 writes an `error` line and `router_check.vllm_fused_topk` reads `unavailable`; report
  it and install nothing. The rest still runs.
- If a stage runs out of memory at 32,768 timing tokens, rerun it with `--timing-tokens 1,16,64,256,1024,8192`
  into `<OUT>/<stage>b` and say so.

## Rules

These are the same as for the other handoffs:
- Start with a clean tree and idle GPUs, and leave the tree clean.
- Set no NCCL variables and install nothing.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-g7b-results-20261209`. Do **not** push the `.pt` dumps
  (about 130 MB each); delete them after B1 to B3 finish.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed (check the vLLM log).
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-g7b-20261209
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/rfc872-t25-g7b-20261209/README.md > <OUT>/README-t25-g7b.md
mkdir -p <OUT>/T0 <OUT>/A1 <OUT>/A2 <OUT>/B1 <OUT>/B2 <OUT>/B3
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

## A1, A2 (parallel), then B1 to B3 (parallel)

```bash
cd <RLK>
export PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD)
TT=1,16,64,256,1024,8192,32768
P=scripts/check_moe_g7_probe.py
CUDA_VISIBLE_DEVICES=0 RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 \
  python $P --experts det --router-check --dump <OUT>/A1/cublaslt.pt --timing-tokens $TT \
  --out <OUT>/A1/det-cublaslt.json > <OUT>/A1/det-cublaslt.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python $P --experts splitk_control --timing-tokens 1024 \
  --out <OUT>/A2/splitk-control.json > <OUT>/A2/splitk-control.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 RL_KERNEL_DET_GEMM_BACKEND=sm90 \
  python $P --experts det --compare-dump <OUT>/A1/cublaslt.pt --timing-tokens 1024 \
  --out <OUT>/B1/det-sm90.json > <OUT>/B1/det-sm90.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python $P --experts vllm --router-check --stage-report --compare-dump <OUT>/A1/cublaslt.pt \
  --timing-tokens $TT --out <OUT>/B2/vllm.json > <OUT>/B2/vllm.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python $P --experts torch --compare-dump <OUT>/A1/cublaslt.pt --timing-tokens $TT \
  --out <OUT>/B3/torch.json > <OUT>/B3/torch.log 2>&1 &
wait
rm -f <OUT>/A1/cublaslt.pt
for f in <OUT>/[AB]*/*.log; do echo "$f: $(tail -1 $f)"; done > <OUT>/exits.txt
```

**Expected:**
- A1 and B1 print `"pass": true`.
- A2 prints `"control": true, "detected": true, "pass": true`, with the row-invariance checks `false` and
  `run_to_run` `true`.
- B2 and B3 exit 0 with `pass: null`.

**Note on A1 vs B2 router check:** A1 runs under the `cublaslt_nosplitk` process environment (cuBLASLt preferred,
1-byte workspace, set by the first `det_gemm` call before the router check); B2 runs under default cuBLAS. Their
`router_gemm_row_invariance_*` results therefore show whether the G2 environment alone makes the router
projection row-invariant.

**B200 dry run (this commit, 2026-12-09; torch, vllm and splitk_control only, det is SM90 only):**
- `splitk_control`: `detected: true`, `pass: true`; all four row-invariance checks `false`, `run_to_run` `true`.
- torch and vllm: run-to-run and row-invariance all bitwise (as in round 1).
- `router_check`, 4,096 tokens: on continuous logits, torch top-k and vLLM `fused_topk` pick the reference route
  sets and slot order on every token, but gates differ from the reference in the last bits (max 4 and 5 ULP). On
  tie-heavy logits, route sets match; vLLM keeps the reference slot order on every token, torch top-k on none.
- `router_gemm_row_invariance_fp32` and `_bf16`: **not bitwise** (default cuBLAS): the router projection is not
  row-invariant on its own.
- `cross_backend` vllm vs torch: not bitwise (expected: different kernels).
- Timing medians at 1 / 16 / 64 / 256 / 1,024 / 8,192 / 32,768 tokens: torch 0.8 / 6.6 / 9.0 / 9.1 / 9.2 / 10.1 /
  15.1 ms; vllm 1.3 / 1.3 / 1.5 / 1.8 / 2.2 / 4.4 / 9.5 ms.

## Results

Push `<OUT>` (JSON reports, logs, `env.txt`, `tests.txt`, `exits.txt`; no `.pt`) to
`handoff/h100-rfc872-t25-g7b-results-20261209`. Add a `RESULTS.md` table with these columns:
- stage, backend id, `verdict.pass` (and `verdict.detected` for A2);
- each check;
- `timing_ms` medians at every token count;
- `cross_backend.batch` and `cross_backend.probe` (`bitwise`, `mismatched_elements`, `max_ulp`) for B1 to B3;
- from A1 and B2 `router_check`: for `continuous` and `tie_heavy`, each candidate's `route_set_mismatch_tokens`,
  `slot_order_mismatch_tokens` and `gates_route_matched.bitwise`; and both `router_gemm_row_invariance_*.bitwise`.
