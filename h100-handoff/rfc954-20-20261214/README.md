# H100 handoff: Qwen3.8-27B GDN token-serial recurrence, RFC #954 row 20 (2026-12-14)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap), row 20 `gdn_recurrence_token_serial` (WS1 P0, stage S1,
one H100): the FP32 token-serial canonical recurrence at 16 QK / 48 V heads, one arithmetic for prefill, decode,
cached continuation and the training forward. `main` and `test-qwen38-27b` have only the CPU reference. This change adds the
CUDA kernel (`csrc/cuda/linear_attn/gdn_recurrence.cu`), a Triton port and tests at the model size. No checkpoint. Nothing is
imported from the open GDN PRs; the op takes the FP32 `q`, `k`, `g`, `beta` that row 19 produces as plain tensors, so this
branch does not depend on rows 18 / 19 in code.

**Pinned here (a choice, stated plainly):** the §4 item 3 executable specification is not written yet, so this row pins
its own, in the kernel header and in `docs/operators/gdn-recurrence.md`: per token `D = S * exp(g)`,
`delta = (v - R(D * k)) * beta`, `U = D + delta * k`, `out = R(U * q)`, `S = U` rounded to the state dtype after every
token; `R` = lane-strided left fold plus xor butterfly (the row 19 reduction); every operation an explicit IEEE intrinsic.
The tree differs from the CPU reference's `R32`; the maintainers should confirm or replace it.

| Check | Test |
|---|---|
| CUDA bits equal the executable specification (token-serial PyTorch, explicit FP32 ops in the pinned order): FP32 and BF16 state, FP32 and BF16 output; empty, 1, 2, 5, 17 and 40 token sequences, shuffled slots | `tests/ops/linear_attn/test_gdn_recurrence_token_serial.py` |
| BF16 state rounds after every token (observable against an FP32 state) | same file |
| bitwise invariant to chunk boundaries (1, 64, 149, several cuts), to a 100-token prompt followed by one-token decode calls, to batch composition, packing order and the state slot; untouched slots and empty sequences keep their bits | same file |
| no-grad and grad-enabled entries equal; Triton tracks the specification (bits equal to CUDA reported) and keeps the same invariances; invalid calls rejected | same file |
| L1 size (8192 tokens, 48 heads): split-invariant at 1024, time and extra memory reported | same file |

**Missing, stated plainly**

* Forward only (the backward is row 21). No native-provider comparison: "strict vs native latency" at L1 is not measured here; only the
  strict kernel's time and extra memory are recorded.
* "Strict training and strict rollout equal bits": this op has one entry and no autograd binding before row 21, so the test compares
  no-grad, grad-enabled and chunked / one-token calls.
* Row 17 (projection layout) is not available, so inputs are synthetic.
* No ROCm / Ascend build of the new kernel was compiled.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit, `177534965fb1f9a1beea4d18f763d1d9eeeef039`: `test-qwen38-27b` @ `893079928`
plus one commit (the row 20 change). There is no other base commit.

**Scripts:** use only these: `h100-handoff/rfc954-20-20261214/run.sh` and `tests/ops/linear_attn/test_gdn_recurrence_token_serial.py`.

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` (`python setup.py build_ext --inplace`); environment check | 1 H100 | 25 min |
| **S1** | the row 20 test file (18 tests) | 1 H100 | 10 min |
| **S2** | the other tests of `tests/ops/linear_attn` (state contract), regression check | 1 H100 | 10 min |

On B200 S1 took 8 s and S2 6 s. The cold build was not timed. Book 45 minutes on one card; memory is under 1 GiB.
If S0 fails, stop and report.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* Push only the results branch `handoff/h100-rfc954-20-results-20261214`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (tracebacks, `env.txt` and
  `build.log` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `177534965fb1f9a1beea4d18f763d1d9eeeef039`; stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` must show almost no memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0 (`CUDA_HOME`
set to the toolkit that matches torch), Triton 3.7.1, `ninja` on `PATH`. `setup.py` targets the visible GPU's
architecture, so build on the H100 node itself. Compile caches are node-local and run-unique.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-20-20261214
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 177534965fb1f9a1beea4d18f763d1d9eeeef039
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-20-20261214/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `build rc=0`; `capability (9, 0)`; `gdn_recurrence_token_serial True`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **18 passed**, no skips.
* S2: `0 failed`, `0 errors`; **35 passed**, 18 deselected, no skips.

A failure is not retried with other settings. Re-run only the failing test once with `-x -s` and keep both logs.

**What to read from the output** (printed with `-s`, informational): `[recurrence-triton-vs-spec]`, `[recurrence-triton-vs-cuda]` and `[recurrence-l1]` (time and extra memory per family).

**B200 dry run** (the same `run.sh`, one B200, warm build): S0 trees empty; S1 18 passed; S2 35 passed, 18 deselected.
`[recurrence-l1]`: CUDA 11.3 ms, Triton 6.8 ms for 8192 tokens, extra memory 97.5 MiB (the BF16 output and the cloned state bank). Triton vs the specification: max relative 2.0e-7 (output) and 2.3e-7 (state) over 60 tokens; bits equal to CUDA in 15.1 % of output elements.

## What only H100 can check

* that the CUDA kernel builds for sm_90 and stays bitwise equal to the executable specification there (the specification runs torch CUDA ops on the same card; the B200 run is sm_100a code and `expf` library code is not assumed identical across architectures);
* that the Triton port holds the invariances with Triton 3.7.1 sm_90a codegen, and the L1 timing on H100.

## Return

Push to `handoff/h100-rfc954-20-results-20261214`: `results/S0/` (`env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`,
`tree-after.txt`, the redacted last 3 lines of `build.log`), `results/S1/` and `results/S2/` (`tests.txt`, redacted `junit.xml`), and
`results/RESULTS.md` with one row per step (passed / skipped / failed), the first line of every failure, any skip, and the
`-s` report lines. Strip host names, paths and IP addresses first, and check the logs.
