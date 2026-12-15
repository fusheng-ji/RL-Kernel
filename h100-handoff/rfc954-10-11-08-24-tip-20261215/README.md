# H100 handoff: Qwen3.8-27B dense shapes on the `test-qwen38-27b` tip, RFC #954 rows 10, 11, 08, 24 (2026-12-15)

## Why

RFC RL-Align/RL-Kernel#954 rows 10 `dense_gemm_shapes`, 11 `swiglu_ffn_17408`, 08 `embedding_v248320`
and 24 `lm_head_selected_logp` (WS1, stage S1, one H100). PRs #1151 (row 08), #1152 (row 10, draft),
#1153 (row 11) and #1154 (row 24) target `test-qwen38-27b`. The first H100 round (2026-12-13) ran the four
rows on `main` @ `16515290b`. `test-qwen38-27b` has since gained #1105 (`893079928`, fused-leaf Triton
`det_gemm`), which changes the Triton backend these tests exercise; only B200 has been run on that tip
(112 passed, 63 skipped, 0 failed in both modes). This round repeats the first round's run unchanged on the
tip, to see whether anything moved on Hopper.

Checks are the first round's, on synthetic tensors with the model's shapes (hidden 5120, FFN 17408,
vocabulary 248320, GDN 16 QK / 48 V heads, attention 24 Q / 4 KV heads of D256). No checkpoint, no test
file changed. Hopper bits are their own qualification: never compare them with B200 bits.

| Row | Test file |
|---|---|
| 10 | `tests/ops/gemm/test_det_gemm_qwen38_shapes.py` |
| 11 | `tests/layers/test_qwen38_27b_ffn.py` |
| 08 | `tests/ops/embedding/test_embedding_v248320.py` |
| 24 | `tests/ops/logprob/test_lm_head_selected_logp.py` |

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`617b5874b86324a7a7c04c09eb0f9371de6c8062`: `test-qwen38-27b` @ `893079928` plus the four rows (merge).
`run.sh` stops with exit 3 if `HEAD` is not this commit.

**Scripts:** use only these:

* `h100-handoff/rfc954-10-11-08-24-tip-20261215/run.sh` (pin check, build, environment check, both pytest runs)
* the four test files above

## Resources

One H100 is enough (memory stays well under 40 GiB); a second card is not used. Host: 32 CPU cores
(`MAX_JOBS=32`), **step memory cap 256 GB** (a 64 GB cap killed a larger build of the same project
earlier; this build is smaller, but do not go below 256 GB). `ninja` on `PATH`.

| Task | What | Cap |
|---|---|---|
| **S0** | pin check; build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1 KERNEL_ALIGN_FORCE_SM90=1`; environment check | 25 min |
| **S1a** | the four files with the cuBLASLt no-split-K startup contract exported (backends `sm90`, `cublaslt_nosplitk`, `triton`) | 20 min |
| **S1b** | the same files without the contract (strict entry points use `sm90`) | 20 min |

Expected wall time about 15 to 30 minutes in total (a warm or cold build is a few minutes; the tests took
33 s and 15 s on B200). Hard budget: **1.5 h on one H100 (1.5 GPU-hours)**, which covers S0 + S1a + S1b at
their caps (65 min) plus the one allowed rerun of S0 (25 min). If S0 fails, stop and report; run S1a and
S1b even if the other fails.

## Rerun rule

* A test failure is a result: **no rerun, no other settings, no loosened check.** The four known failures
  below repeating is a result, not a new defect.
* One rerun of the whole `run.sh` (new `<OUT>/run2`) is allowed only for a start-up failure outside the test
  arm: build or link error unrelated to the code (out-of-memory kill, file-system or cache error), `import`
  failure, or a node problem before any test started. Keep both logs and say why you reran.
* Nothing else is rerun.

## Rules

* Clean tree before and after. The GPU is idle at start (`<OUT>/run/S0/gpus-before.txt` shows almost no
  memory in use). Install nothing.
* Push only the results branch `handoff/h100-rfc954-10-11-08-24-tip-results-20261215`.
* Redaction: nothing pushed may contain site, host or node names, user names, job ids, absolute paths, IP
  addresses, PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>`
  (pytest tracebacks print them; `junit.xml` too).
* Commit with `git commit -s`. No AI attribution lines.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0,
Triton 3.7.1, `ninja` on `PATH`, `CUDA_HOME` = the CUDA 13.0 toolkit, `LD_LIBRARY_PATH` without libcudart.
If it differs, say which. `setup.py` targets the visible GPU's architecture, so build on the H100 node itself.
Compile caches are node-local and run-unique (`run.sh` sets them).

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-10-11-08-24-tip-20261215
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 617b5874b86324a7a7c04c09eb0f9371de6c8062
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-10-11-08-24-tip-20261215/README.md > <OUT>/README-rfc954.md
git show FETCH_HEAD:h100-handoff/rfc954-10-11-08-24-tip-20261215/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected result (from the 2026-12-13 H100 round on `main`, same four test files)

**S0:** `build rc=0`; capability `(9, 0)`; `_C` inside `<RLK>`; `det_gemm_sm90 True`;
`fused_linear_logp_sm90`, `embedding_sm90_forward`, `swiglu_packed_forward`, `det_gemm_db_transposed`
`True`; `det_gemm_rowwise_fwd_fp32 False` (not bound); `tree-before.txt` and `tree-after.txt` empty.

**S1a** (176 tests): **161 passed, 11 skipped, 4 failed.** The 4 failures are known and expected, all
`cublaslt_nosplitk` on the two 5120 -> 48 GDN projections:

* `test_forward_is_invariant_to_row_count_and_position[cublaslt_nosplitk-gdn_in_proj_b]` and `[...-gdn_in_proj_a]`
  (`slice [129:130]`)
* `test_weight_gradient_is_repeatable_and_independent_of_output_slicing[cublaslt_nosplitk-gdn_in_proj_b]` and
  `[...-gdn_in_proj_a]` (`dW rows [16:18]`)

The 11 skips are the Triton dW-above-2**24-elements cells (reason starts "Triton det_gemm tree reduction
launches"). (The 2026-12-13 README said 164 passed; the measured count was 161 + 4 failed, so that number was
one too high even without the failures.)

**S1b** (176 tests): **115 passed, 61 skipped, 0 failed.** The skips are the same 11, plus 50
`cublaslt_nosplitk` cells that need the startup contract (43 in the GEMM file, 7 in the FFN file).

**Findings, not defects:** any other failure, any other skip, a different count, or one of the four failures
no longer failing is a **result to report**, with the test id and the first line of the error. Pay particular
attention to the `triton` cells: the Triton `det_gemm` is the part #1105 changed.

**What should match B200 on this tip.** Every `sm90` and `triton` cell passes on both (no failure outside
`cublaslt_nosplitk`); the same 11 Triton-dW skips; embedding and FFN files fully green for the backends
that exist on both; every `[dW-layout]` and `[ffn-dW-layout]` line `permuted_equal=False` (a fixed
reduction tree does not survive a token permutation; the canonical-session tests are the contract). Numbers
need not match: B200 measured `max_abs_logp_err` 1.1e-5, `rel_dX_err` 8.2e-3; the first H100 round measured
2.09e-5 and 3.5e-3 (contract set) / 9.9e-3 (not set). They must stay under their bounds (logp 1e-3, backward
2e-2). On B200 the whole set is 112 passed, 63 skipped, 0 failed in both modes (the 63 are 50 + 11
`cublaslt_nosplitk` / Triton cells and 2 SM90-only embedding cells); H100 adds the 43 + 7 `cublaslt_nosplitk`
and the 2 SM90 embedding cells.

**What to read from the output** (printed with `-s`, informational, never a failure): the `[dW-layout]`,
`[ffn-dW-layout]`, `[logp-vs-fp64]`, `[bwd-vs-fp32]` and `[embedding-raw-dW]` lines, as in the first round.

## What only H100 can check

* the `cublaslt_nosplitk` backend (SM90-only), including the N = 48 failures above;
* the Hopper embedding kernel and its canonical weight gradient;
* whether the fused-leaf Triton `det_gemm` of #1105 keeps the row-count invariances on Hopper at every shape
  family (the B200 run cannot tell);
* whether any bound is tighter or looser on Hopper.

## Return

Push to `handoff/h100-rfc954-10-11-08-24-tip-results-20261215`:

* `results/S0/`: `env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`, `tree-after.txt`, and a
  redacted `build-tail.txt` (the last 3 lines of `build.log` are linker commands full of absolute paths:
  replace every path with `<RLK>` / `<ENV>` first, or send only the return code);
* `results/S1a/` and `results/S1b/`: `tests.txt` and `junit.xml` (redacted);
* `results/RESULTS.md`: one row per step with passed / skipped / failed counts, whether each of the four
  known failures repeated, the first line of every other failure, any skip not in the list above, and the
  `-s` report lines.

Strip site and host names, paths, job ids and IP addresses first, and check the logs.
