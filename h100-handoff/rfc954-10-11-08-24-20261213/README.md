# H100 handoff: Qwen3.8-27B dense shapes, RFC #954 rows 10, 11, 08, 24 (2026-12-13)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 / WS2 kernel roadmap), rows 10 `dense_gemm_shapes`,
11 `swiglu_ffn_17408`, 08 `embedding_v248320` and 24 `lm_head_selected_logp` (WS1, stage S1, one
H100). The checks run on synthetic tensors with the model's shapes (hidden 5120, FFN 17408,
vocabulary 248320, GDN 16 QK / 48 V heads, attention 24 Q / 4 KV heads of D256). No checkpoint.
The dev branch `test-qwen38-27b` does not exist yet, so the four branches were cut from `main`
@ `16515290b` (row 11 and row 24 stack on row 10; row 08 is independent) and are merged in this
handoff.

The question is whether the strict backends keep each row's bitwise invariances at these sizes
on Hopper. These bits are their own qualification: never compare them with B200 bits.

| Row | What is checked | Test file |
|---|---|---|
| 10 | every dense linear (GDN `in_proj_qkv/z/b/a`, `out_proj`; attention `q_proj` with gate, `k/v/o_proj`; FFN gate / up, fused gate-up, down): forward and dX bitwise invariant to row count and row position; dW repeatable, independent of output slicing, and invariant to row order, chunking and padding through the canonical session | `tests/ops/gemm/test_det_gemm_qwen38_shapes.py` |
| 11 | strict FFN 5120 / 17408: forward invariance, fused vs separate gate/up, training forward = packed rollout entry, dX invariance, dW repeatable | `tests/layers/test_qwen38_27b_ffn.py` |
| 08 | embedding 248320 x 5120: forward is a bitwise gather invariant to batch shape, packing, order and padding; dW through `canonical_embedding` invariant to row order, chunking and padding rows, within 1 BF16 ulp of FP64 | `tests/ops/embedding/test_embedding_v248320.py` |
| 24 | `lm_head_selected_logp` (new, `rl_engine/backends/cuda/logprob/lm_head_selected_logp.py`): raw logp / lse invariance, trainer = no-grad = serving entry, padded vocabulary rows masked, FP64 bound, row-invariant backward, `independent_recompute` flag and comparison helper | `tests/ops/logprob/test_lm_head_selected_logp.py` |

**What the B200 dry run found (and what changed because of it)**

* The generic `sm90_deterministic_linear_logp` backward uses FP32 cuBLAS and its dX rows are
  **not** invariant to the row count at V = 248320. `lm_head_selected_logp` therefore has its own
  backward (logits recomputed row by row with the strict kernel, dlogits rounded once to BF16,
  two strict `det_gemm` products). The generic backward is unchanged for the existing models.
* `det_gemm` picks between a tiled kernel (needs `K % 32 == 0` and `N % 64 == 0`) and a scalar
  kernel by shape, never by the row count, and the two give different bits. The 5120 -> 48 GDN
  projections (`in_proj_b`, `in_proj_a`) use the scalar kernel. The dW slicing check keeps the
  kernel flavor of the full GEMM.
* The Triton `det_gemm` port fails closed with an invalid-argument launch error when a dW
  output has more than 2**24 elements (its reduction launches `ceil(M*N/256)` blocks on grid
  axis 1, limit 65535). The tests skip those cases with that reason. Not touched here.
* `_C.det_gemm_rowwise_fwd_fp32` is not bound in the extension, so the `cuda` family of
  `canonical_linear_fp32` cannot run. The strict CUDA dW is covered by feeding the canonical
  session with the strict backend as its reducer.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`59e84bfa5a8ef4be9a326bb273cf4d27b682a9ab`: `main` @ `16515290b` plus the four rows.

**Scripts:** use only these:

* `h100-handoff/rfc954-10-11-08-24-20261213/run.sh` (build, environment check, both pytest runs)
* `tests/ops/gemm/test_det_gemm_qwen38_shapes.py`
* `tests/layers/test_qwen38_27b_ffn.py`
* `tests/ops/embedding/test_embedding_v248320.py`
* `tests/ops/logprob/test_lm_head_selected_logp.py`

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1 KERNEL_ALIGN_FORCE_SM90=1`; environment check | 1 H100 | 25 min |
| **S1a** | the four test files with the cuBLASLt no-split-K startup contract exported (backends `sm90`, `cublaslt_nosplitk`, `triton`) | 1 H100 | 20 min |
| **S1b** | the same files without the cuBLASLt contract (strict entry points use `sm90`) | 1 H100 | 20 min |

`run.sh` runs S0, S1a and S1b in this order. On B200 the tests took 33 s (S1a) and 15 s (S1b)
with a warm build; a cold build was not timed in this round (ninja on `PATH` keeps it to a few
minutes), so the caps above are generous. One GPU is enough; memory stays well under 40 GiB. If S0 fails, stop and report; run
S1a and S1b even if the other fails.

**Not covered:**

* TP / CP slicing of these GEMMs (WS2, rows 30 and later) and the full-model chain (row 27).
* Rows 09, 12 and later (RMSNorm, Q/K norm, GDN, attention).
* Performance: the tests record nothing about speed.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* Push only the results branch `handoff/h100-rfc954-10-11-08-24-results-20261213`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names,
  absolute paths, IP addresses, PCI ids, GPU UUIDs. Replace
  absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (pytest tracebacks print them).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `59e84bfa5a8ef4be9a326bb273cf4d27b682a9ab`;
stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` (written by `run.sh`: index, name, memory only) must show almost no
memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130,
CUDA 13.0, Triton 3.7.1, `ninja` on `PATH`. If it is missing, use any torch 2.13/2.14 + Triton
3.7/3.8 environment that builds `_C`, and say which. `setup.py` targets the visible GPU's
architecture, so build on the H100 node itself. Compile caches are node-local and run-unique
(`run.sh` sets them).

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-10-11-08-24-20261213
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 59e84bfa5a8ef4be9a326bb273cf4d27b682a9ab
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-10-11-08-24-20261213/README.md > <OUT>/README-rfc954.md
git show FETCH_HEAD:h100-handoff/rfc954-10-11-08-24-20261213/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## S0: build and environment

**Expected** (`<OUT>/run/S0/env.txt`): capability `(9, 0)`; `_C` inside `<RLK>`;
`det_gemm_sm90 True`; `fused_linear_logp_sm90`, `embedding_sm90_forward`,
`swiglu_packed_forward`, `det_gemm_db_transposed` all `True`; `det_gemm_rowwise_fwd_fp32 False`
(not bound; see above). `tree-before.txt` and `tree-after.txt` are empty.

## S1a and S1b: the tests

**Pass**

* S1a: `0 failed`, `0 errors`; **164 passed, 11 skipped**. The 11 skips are all the Triton
  dW-above-2**24-elements case (reason text starts "Triton det_gemm tree reduction launches").
* S1b: `0 failed`, `0 errors`; **114 passed, 61 skipped**: the same 11, plus 50
  `cublaslt_nosplitk` cells ("needs CUBLAS_WORKSPACE_CONFIG ..." / "validated only on SM90").
* Any other skip, or fewer passes, is a finding: report which test and its reason line.

A failure is not retried with other settings. Re-run only the failing file once with
`-x -s` to see whether it repeats, and keep both logs.

**What to read from the output** (printed with `-s`, informational, never a failure):

* `[dW-layout] <backend>/<shape>: permuted_equal=... zero_grad_padding_equal=...`: whether the
  raw weight gradient survives a token permutation or zero-gradient padding rows. A fixed
  reduction tree normally does not; the canonical session tests are the contract.
* `[ffn-dW-layout] <backend>: gate/up/down_permuted_equal=...`: the same for the FFN.
* `[logp-vs-fp64] max_abs_logp_err=... max_abs_lse_err=...`: the strict logp against an FP64
  reference (bound 1e-3).
* `[bwd-vs-fp32] rel_dX_err=... rel_dW_err=...`: the row-24 backward against an FP32 autograd
  reference (bound 2e-2, relative to the gradient scale).
* `[embedding-raw-dW] repeatable=... permuted_equal=...`: the raw SM90 embedding backward
  (H100 only).

**B200 dry run** (the same `run.sh` on one B200, same code, `det_gemm` SM90 path compiled for
sm_100a): S1a and S1b each `112 passed, 63 skipped, 0 failed` (the 63: 43 + 7
`cublaslt_nosplitk` cells that need Hopper, 11 Triton dW cells, 2 SM90 embedding cells that need
Hopper); `tree-before` / `tree-after` empty. Measured: `max_abs_logp_err` 1.1e-5 and
`max_abs_lse_err` 1.1e-5 against FP64; `rel_dX_err` 8.2e-3 and `rel_dW_err` 3.0e-3 against FP32
autograd; every `[dW-layout]` / `[ffn-dW-layout]` line `permuted_equal=False` and
`zero_grad_padding_equal=False`; S1a 33 s, S1b 15 s for the tests.

## What only H100 can check

The B200 run exercises the test logic and the `sm90` / Triton backends (the tiled `det_gemm`
kernel runs on sm_100a). It cannot check:

* the `cublaslt_nosplitk` backend (SM90-only by design) for rows 10, 11 and 24, in forward,
  dX and dW at every shape family;
* the Hopper embedding kernel (`SM90EmbeddingOp`, hard-gated to compute capability 9) and its
  canonical weight gradient;
* whether the tiled `det_gemm` kernel built for sm_90a gives the same invariances as the
  sm_100a build (the arithmetic is the same source; the compile target differs);
* whether any bound (FP64 / FP32 references, 1 BF16 ulp) is tighter or looser on Hopper.

## Return

Push to `handoff/h100-rfc954-10-11-08-24-results-20261213`:

* `results/S0/`: `env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`, `tree-after.txt`,
  and a redacted `build-tail.txt` (the last 3 lines of `build.log` are linker commands full of
  absolute paths: replace every path with `<RLK>` / `<ENV>` first, or send only the return code);
* `results/S1a/` and `results/S1b/`: `tests.txt` and `junit.xml` (redacted);
* `results/RESULTS.md`: one row per step with passed / skipped / failed counts, the first line
  of every failure, any skip that is not in the expected list, and the `-s` report lines above.

Strip host names, paths and IP addresses first, and check the logs.
