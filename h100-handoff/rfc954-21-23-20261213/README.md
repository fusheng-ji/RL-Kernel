# H100 handoff: Qwen3.8-27B GDN backward and state lifecycle, RFC #954 rows 21 and 23 (2026-12-13)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap), rows 21 `gdn_backward` and 23
`gdn_state_lifecycle` (WS1, stage S1, one H100). The checks run on synthetic tensors with the
model's GDN geometry (16 QK heads, 48 V heads, head dims 128 / 128, conv width 4, 10240 conv
channels) and at the L1 length (8192 tokens). No checkpoint.

**What this handoff is, and what it is not.** `main` has no GDN device kernel. The Triton operators
of open PR #919 (conv, gates / L2 norm, recurrence) and the backward of open PR #1113 (recurrence,
gates, L2 norm backward and state gradients) are the code under test. This handoff qualifies them at
the Qwen3.8-27B geometry. It does **not** contain a CUDA kernel, so it does not close rows 21 or 23
(row 23's state-byte equality with vLLM needs the vLLM binding). The new test files go through the
public entry points (`rl_engine.ops.linear_attn`), so the same files qualify a CUDA backend behind them.

**Missing, stated plainly**

* CUDA kernels for rows 18-21 (not started); each needs a Triton port under §4 item 13 and the
  Triton side is what is tested here.
* Row 22 (`gdn_gated_norm_out_proj`) is not covered: the gated RMSNorm `w * norm(x) * silu(z)` is not on
  `main`, #919 or #1113 (a CUDA version exists only on the `test-qwennext` lineage, which the RFC lists
  as prior art, not importable). The 6144 -> 5120 `out_proj` GEMM is covered by row 10's `gdn_out_proj`
  family.
* Row 23 "state bytes equal between trainer and vLLM": only the trainer-side operators are tested
  here. The vLLM side needs rows 39 and 62. The tests check the equivalent operator property: a
  prefill pass and an incremental (rollout-style) path give equal state bytes at every boundary tested.
* Row 23 "reset after a weight update" is an orchestration rule. The test checks the operator part:
  a zeroed bank equals a fresh bank, and a stale bank gives different bits (so staleness is detectable).
* Row 21's FP64 bound is declared here as 2e-4 relative (FP32 inputs) and 2e-2 to 3e-2 for BF16
  inputs, copied from #1113's tests; the RFC leaves "the declared bound" to the row.
* Row 17 (luoyueyuguang) real-weight index round-trip is not tested; the channel layouts come from #919.

| Row | What is checked | Test |
|---|---|---|
| 21 | gradients of the recurrence vs an FP64 autograd oracle at 48 V heads (dqkv, da, db, dA_log, ddt_bias, dstate); bitwise independent of the checkpoint interval (1..1000), of repetition, of packing and slot, and of splitting over calls with state handoff; BF16 inputs; gates, L2 norm and conv backward repeat bitwise and match FP64; 8192-token backward runs | `tests/ops/linear_attn/test_gdn_qwen38_27b_backward_state.py` (first 13 test cases) |
| 23 | conv and recurrent state bytes equal between one-pass prefill and incremental prompt + decode at boundaries 1024, 1025, 1026, 1041, 1088, 1100; rollout state replayed into a response-only training pass reproduces the response outputs and gradients bitwise; slot reuse does not leak the previous sequence; padding sequences and unused slots keep their bytes, input banks are not modified; stale state differs, reset equals fresh | same file (last 5 tests) |

The file `tests/ops/linear_attn/test_gdn_qwen38_27b.py` (rows 18-20, forward invariances, 22 tests) is in
this pin too and is run as S2. If the rows 18-20 handoff (`handoff/h100-rfc954-18-19-20-20261213`) has
already run, S2 repeats it at this pin.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`25c15884067089d81a2e7d7179def781b1c24741`: `main` @ `16515290b`, merged with the head of PR #919
(`715cb65e0`, public) and the head of PR #1113 (`bad377cef`, public, stacked on #919), plus three commits
(rows 18-20 test file, forward benchmark, rows 21 and 23 test file). `main` does not contain #919 or
#1113; this base is only for this handoff.

**Scripts:** use only these:

* `h100-handoff/rfc954-21-23-20261213/run.sh` (environment check and three pytest runs)
* `tests/ops/linear_attn/test_gdn_qwen38_27b_backward_state.py`
* `tests/ops/linear_attn/test_gdn_qwen38_27b.py`

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | environment check; nothing is compiled (the operators are Triton) | 1 H100 | 5 min |
| **S1** | rows 21 and 23 test file (18 tests) | 1 H100 | 15 min |
| **S2** | rows 18-20 test file (22 tests) | 1 H100 | 10 min |
| **S3** | every other GDN test in the tree: #919 and #1113 operator tests and the CPU references | 1 H100 | 15 min |

On B200 S1 took 53 s, S2 12 s and S3 92 s (all with a cold Triton cache). Book 45 minutes on one
card. The 8192-token backward needs about 3 GiB beyond its inputs, so an idle card with 16 GiB free is
enough. If S0 fails, stop and report.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* Push only the results branch `handoff/h100-rfc954-21-23-results-20261213`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute
  paths, IP addresses, PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>`
  or `<HOME>` (pytest tracebacks and `env.txt` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `25c15884067089d81a2e7d7179def781b1c24741`;
stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` must show almost no memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130,
Triton 3.7.1 (a different Triton gives different bits; say which one was used). Compile caches are
node-local and run-unique (`run.sh` sets them).

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-21-23-20261213
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 25c15884067089d81a2e7d7179def781b1c24741
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-21-23-20261213/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `capability (9, 0)`; `operators and fp64 oracle importable True`; `tree-before.txt` and
  `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **18 passed**, no skips.
* S2: `0 failed`, `0 errors`; **22 passed**, no skips.
* S3: `0 failed`, `0 errors`; **273 passed**. One skip is allowed, and only for the reason
  "needs the audited vLLM 0.30.0 decode kernel" (when that vLLM is not installed on the H100).
* Any other skip, or fewer passes, is a finding: report which test and its reason line.

A failure is not retried with other settings. Re-run only the failing test once with `-x -s` to see
whether it repeats, and keep both logs.

**What to read from the output** (printed with `-s`, informational, never a failure):

* `[bwd-vs-fp64] lengths=... out=... dqkv=... da=... db=... dA_log=... ddt_bias=... dstate=...`:
  relative error of each gradient against the FP64 oracle.
* `[bwd-l1] tokens=8192 fwd_bwd_ms=... peak_extra_mib=...`: forward + backward cost at L1 with BF16
  inputs (the S3 per-test timings are not a measurement).
* `[gates-vs-fp64]`, `[softplus-form]`, `[rec-vs-cpu]` from S2 (see the rows 18-20 handoff).

**B200 dry run** (the same `run.sh`, one B200, same code): `tree-before` / `tree-after` empty; S1 18
passed, S2 22 passed, S3 273 passed. Measured: relative errors against FP64 of 1.5e-7 to 3.3e-7 for every
gradient (the bound is 2e-4), `dstate` 5e-9 and 1.0e-7; `[bwd-l1]` 2035 ms forward + backward and
2957 MiB peak extra memory at 8192 tokens (2585 ms in an earlier run on the same card type).

## What only H100 can check

* whether the bitwise invariances (checkpoint interval, packing, split handoff, boundary state bytes,
  rollout-state replay) hold with Triton 3.7.1 codegen for sm_90a. The B200 run is sm_100a codegen.
  H100 bits are not compared with B200 bits.
* backward cost and memory at L1 on Hopper (the budget input of §4 item 16; 2 s on B200, which the
  token-serial strict path is expected to make the dominant GDN training cost).

## Return

Push to `handoff/h100-rfc954-21-23-results-20261213`:

* `results/S0/`: `env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`, `tree-after.txt`;
* `results/S1/`, `results/S2/`, `results/S3/`: `tests.txt` and `junit.xml` (redacted);
* `results/RESULTS.md`: one row per step with passed / skipped / failed counts, the first line of
  every failure, any skip not in the list above, and the `-s` report lines.

Strip host names, paths and IP addresses first, and check the logs.
