# H100 handoff: #872 task 25, P3b: grouped BF16 expert GEMM backend (2026-12-09)

Independent of the P3a handoffs (`c2dd7320a`, `1699a786b`); run in any slot.

## Why

RL-Align/RL-Kernel#872 task 25, plan step P3b (decision D14). The strict G7 expert GEMM today is one `det_gemm`
`cublaslt_nosplitk` call per expert: 46 ms per Qwen3-30B-A3B-shaped MoE layer at 1,024 tokens on H100, flat from
64 to 8,192 tokens because it is launch-bound. P3b replaces the loop with one grouped launch per GEMM, as a new
backend id with its own bits, qualified by the G7 probe.

The backend (commit `e18fec235`): `rl_engine.backends.cuda.moe.grouped_expert_gemm`, which reuses
`torch._grouped_mm` (CUTLASS grouped GEMM) for the forward, input gradient and weight gradient. Backend id
`rlkernel.moe_grouped_gemm.torch_grouped_mm.v1`. SM90 and SM100 only, no fallback.

B200 (torch 2.13): 17 tests pass; G7 probe all bitwise, split-K control detected; outputs equal the per-expert
`torch.mm` loop bit for bit there. Per layer, forward+backward 1.28 ms (grouped) vs 10.73 ms (torch loop) at 1,024
tokens. Hopper may give different bits from the loop and from `cublaslt_nosplitk`; that is allowed (D14) and is
recorded here.

**Code:** `<RLK>` = RL-Kernel at the parent of this README's commit (task branch through P3a `311aef755`, plus the
backend `e18fec235` and the benchmark `508737a2a`).

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **T0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env; tests | 1 H100 | 15 min |
| **H1** | G7 probe `--experts grouped`, dump, timing curve | GPU 0 | 10 min |
| **H2** | G7 probe `--experts splitk_control` (negative control) | GPU 1 | 5 min |
| **H3** | G7 probe `--experts det` `cublaslt_nosplitk`, compared with H1's dump (recorded) | GPU 1 | 10 min |
| **H4** | layer benchmark fwd and fwd+bwd: `grouped`, `loop_torch`, `loop_det` (`cublaslt_nosplitk`) | GPU 0 | 15 min |

Order: T0; H1 ∥ H2; then H3 ∥ H4 (H3 reads H1's dump). Two GPUs of one H100 node, about 40 minutes in total.

**Gates:**
- T0: `_C` comes from `<RLK>` and `det_gemm_sm90_compiled` is `True` (`env.txt` ends with `True True`); tests:
  `17 passed`.
- H1: `verdict.pass` is `true` and `environment.grouped_gemm_backend` is
  `rlkernel.moe_grouped_gemm.torch_grouped_mm.v1`.
- H2: `verdict.detected` and `verdict.pass` are `true`.
- H4: exit 0 and no `error` entry for `grouped`.
- Recorded, not gated: H3 `cross_backend` (grouped vs `cublaslt_nosplitk` bits), H3 verdict, H4 bit digests across
  paths, all timings.

**Fallback:**
- If the build fails: run H1, H2 and H4 with `--paths grouped,loop_torch` (they do not need `_C`), skip H3, and
  say so.
- If H1 fails a gate, keep its log and still run H2 to H4.

## Rules

These are the same as for the other handoffs:
- Start with a clean tree and idle GPUs, and leave the tree clean.
- Set no NCCL variables and install nothing.
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-p3b-results-20261209`. Do not push the `.pt` dump; delete it
  after H3.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-p3b-20261209
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/rfc872-t25-p3b-20261209/README.md > <OUT>/README-t25-p3b.md
mkdir -p <OUT>/T0 <OUT>/H1 <OUT>/H2 <OUT>/H3 <OUT>/H4
```

## T0: build, env, tests

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/T0/build.log 2>&1
python -c "import torch, os; from rl_engine import _C; print(torch.__version__, torch.cuda.get_device_name(), os.path.basename(_C.__file__), os.path.realpath(_C.__file__).startswith(os.path.realpath('.')), getattr(_C, 'det_gemm_sm90_compiled', lambda: False)())" > <OUT>/T0/env.txt
PYTHONPATH=<RLK> python -m pytest -q -p no:cacheprovider tests/backends/cuda/test_grouped_expert_gemm.py \
  > <OUT>/T0/tests.txt 2>&1
```

**Expected:** `env.txt` ends with `True True`, and `tests.txt` reports `17 passed`.

## H1 ∥ H2, then H3 ∥ H4

```bash
cd <RLK>
export PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD)
LT="CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk"
P=scripts/check_moe_g7_probe.py
TT=1,16,64,256,1024,8192,32768
env CUDA_VISIBLE_DEVICES=0 python $P --experts grouped --dump <OUT>/H1/grouped.pt --timing-tokens $TT \
  --out <OUT>/H1/grouped.json > <OUT>/H1/grouped.log 2>&1 &
env CUDA_VISIBLE_DEVICES=1 python $P --experts splitk_control --timing-tokens 64 \
  --out <OUT>/H2/splitk.json > <OUT>/H2/splitk.log 2>&1 &
wait
env CUDA_VISIBLE_DEVICES=1 $LT python $P --experts det --compare-dump <OUT>/H1/grouped.pt --timing-tokens $TT \
  --out <OUT>/H3/det-cublaslt.json > <OUT>/H3/det-cublaslt.log 2>&1 &
env CUDA_VISIBLE_DEVICES=0 $LT python scripts/bench_grouped_expert_gemm.py --paths grouped,loop_torch,loop_det \
  --out <OUT>/H4/bench.json > <OUT>/H4/bench.log 2>&1 &
wait
rm -f <OUT>/H1/grouped.pt
for f in <OUT>/H*/*.log; do echo "$f: $(tail -1 $f)"; done > <OUT>/exits.txt
```

**Expected:** H1 and H2 print `"pass": true`; H3 prints its verdict; H4 prints one JSON line per path.

## Results

Push `<OUT>` (JSON, logs, `env.txt`, `tests.txt`, `exits.txt`; no `.pt`) to
`handoff/h100-rfc872-t25-p3b-results-20261209`. Add a `RESULTS.md` with:
- H1 and H2 verdicts and checks; H3 verdict and `cross_backend` (`bitwise`, `mismatched_elements`, max ULP);
- `timing_ms` medians for H1 and H3 at every token count, next to round 2 (det 3.3 / 33.3 / 45.7 / 46.1 / 46.3 /
  47.8 / 53.6 ms; torch 1.6 / 14.7 / 19.9 / 20.1 / 20.4 / 22.0 / 27.7 ms);
- H4 per path and token count: `fwd_ms`, `fwd_bwd_ms`, and whether the digests (`out`, `dx`, `dw13`, `dw2`) equal
  across paths.
