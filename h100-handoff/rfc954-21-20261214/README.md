# H100 handoff: Qwen3.8-27B GDN backward (CUDA + Triton), RFC #954 row 21 (2026-12-14)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap), row 21 `gdn_backward` (WS1 P0, stage S1, one H100): deterministic
backward of the GDN conv, gates and recurrence, including state gradients, no atomics. `main` and `test-qwen38-27b` have no
GDN device operators or backward. This change adds the CUDA backward kernels (`csrc/cuda/linear_attn/gdn_backward.cu`,
`gdn_recurrence_backward.cu`) and tests at the model size, **stacked on the code of rows 18, 19 and 20**: the pin below is
`test-qwen38-27b` plus those three row commits (merged) plus the two row 21 commits (CUDA backward, Triton ports). No checkpoint. Nothing is imported from the open GDN PRs.

The Triton ports of the backward (RFC §4 item 13) are included in `rl_engine/backends/shared/triton/linear_attn/backward.py`.
They are not bit-equal to CUDA (`tl.sum` has its own order); they are held to the same FP64 golden and invariances, and the
CUDA-vs-Triton distance is reported.

**Design pinned here (a choice, for the maintainers to confirm):** the recurrence forward can save the state before every
`interval`-th token; the backward replays each chunk with the forward's own arithmetic (bit-identical states), then runs the
reverse pass with thread-per-value-row ascending folds and shared-memory ascending column folds (formulas in
`docs/operators/gdn-backward.md`). The gradient of every dtype rounding, including the per-token BF16 state rounding, is the identity.

| Check | Test |
|---|---|
| conv backward vs FP64 autograd (FP32 and BF16; dx, dweight, dbias, dstate with `dnew_state` chained), reproducible run to run, per-sequence dx and dstate bitwise invariant to packing and slot, untouched slots pass the new-state gradient through | `tests/ops/linear_attn/test_gdn_backward_conv_gates.py` |
| gates and Q/K L2 backward vs FP64 autograd (normalized and not; BF16 and FP32 inputs), reproducible, per-token gradients row-invariant | same file |
| recurrence backward vs FP64 autograd (FP32 and BF16 state; dq, dk, dv, dg, dbeta, dstate incl. state gradient) | `tests/ops/linear_attn/test_gdn_backward_recurrence.py` |
| bitwise independent of the checkpoint interval (1, 3, 7, 16, 33, 64, 128; FP32 and BF16 state), reproducible, per-sequence gradients bitwise invariant to batch composition, packing and slot | same file |
| state gradient chains across a split sequence (to FP32 round-off); L1 size (8192 tokens x 48 heads) runs, time and memory reported | same file |

**Missing, stated plainly**

* No autograd `Function` wrappers: the backward is called explicitly with the forward's
  checkpoints.
* `dweight`, `dbias`, `dA_log` and `ddt_bias` follow the caller's token order (ascending-token FP32 folds), like every raw dW in this
  roadmap; a split sequence matches the unsplit one to FP32 round-off, not bitwise.
* The recurrence backward supports K = V = 128 only. Row 17 (projection layout) is absent, so inputs are synthetic.
* No ROCm / Ascend build of the new kernels was compiled.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit, `1f457ad426396ed496588c257173631dbfcde3a9`: `test-qwen38-27b` @ `893079928`
plus the row 18, 19 and 20 code commits (merged) plus two commits (the row 21 CUDA backward and its Triton ports; the merges of rows 18, 19 and 20 sit below them). There is no other base commit.

**Scripts:** use only these: `h100-handoff/rfc954-21-20261214/run.sh` and `tests/ops/linear_attn/test_gdn_backward_conv_gates.py`, `tests/ops/linear_attn/test_gdn_backward_recurrence.py`, `tests/ops/linear_attn/test_gdn_backward_triton.py`.

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` (`python setup.py build_ext --inplace`); environment check | 1 H100 | 25 min |
| **S1** | the three backward test files (30 tests: CUDA conv/gates, CUDA recurrence, Triton ports) | 1 H100 | 10 min |
| **S2** | the forward tests of rows 18-20 plus the state contract (84 tests) | 1 H100 | 10 min |

On B200 S1 took 21 s and S2 12 s. The cold build was not timed. Book 45 minutes on one card; peak memory is about 5 GiB (the Triton L1 backward test; its partial buffers are 3.2 GiB).
If S0 fails, stop and report.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* Push only the results branch `handoff/h100-rfc954-21-triton-results-20261214`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (tracebacks, `env.txt` and
  `build.log` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `1f457ad426396ed496588c257173631dbfcde3a9`; stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` must show almost no memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0 (`CUDA_HOME`
set to the toolkit that matches torch), Triton 3.7.1, `ninja` on `PATH`. `setup.py` targets the visible GPU's
architecture, so build on the H100 node itself. Compile caches are node-local and run-unique.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-21-triton-20261214
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 1f457ad426396ed496588c257173631dbfcde3a9
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-21-20261214/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `build rc=0`; `capability (9, 0)`; all seven listed `_C` functions `True`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **30 passed**, no skips.
* S2: `0 failed`, `0 errors`; **84 passed**, 30 deselected, no skips.

A failure is not retried with other settings. Re-run only the failing test once with `-x -s` and keep both logs.

**What to read from the output** (printed with `-s`, informational): `[triton-vs-cuda ...]`, `[triton-*-vs-fp64]`, `[triton-rec-bwd-l1]`, `[conv-bwd-vs-fp64]`, `[gates-bwd-vs-fp64]`, `[rec-bwd-vs-fp64]`, `[conv-bwd-split-dw]` and `[rec-bwd-l1]`.

**B200 dry run** (the same `run.sh`, one B200, warm build): S0 trees empty; S1 30 passed; S2 84 passed, 30 deselected.
FP64 autograd relative errors: conv FP32 3.7e-7 (dx) to 4.4e-7 (dweight), BF16 2.5e-3 to 4.0e-3; gates and L2 FP32 about 1e-7 to 2e-7, BF16 about 2e-3 to 3e-3; recurrence FP32 1.4e-7 to 3.7e-7, BF16 state 3e-4 to 2.8e-3. Checkpoint-interval independence and the invariances hold bitwise for CUDA. The Triton ports reach the same FP64 bounds (conv FP32 3.7e-7 to 4.6e-7, gates and L2 FP32 about 1e-7 to 2e-7, recurrence FP32 1.1e-7 to 2.2e-7, BF16 state 3e-4 to 2.8e-3), differ from CUDA by 1e-7 to 4e-7 in FP32 (1e-3 at most in BF16), are reproducible and per-sequence invariant bitwise, and their checkpoint-interval dependence is 0 except interval 1 in FP32 (1e-7). `[triton-rec-bwd-l1]`: 47 ms, 3.8 GiB extra memory. `[rec-bwd-l1]`: 203 ms for 8192 tokens x 48 heads, 774 MiB extra memory (interval 16).

## What only H100 can check

* that the CUDA kernel builds for sm_90 and stays bitwise equal to the executable specification there (the specification runs torch CUDA ops on the same card; the B200 run is sm_100a code and `expf` library code is not assumed identical across architectures);
* that the Triton ports hold the invariances with Triton 3.7.1 sm_90a codegen, and the L1 timing on H100.

## Return

Push to `handoff/h100-rfc954-21-triton-results-20261214`: `results/S0/` (`env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`,
`tree-after.txt`, the redacted last 3 lines of `build.log`), `results/S1/` and `results/S2/` (`tests.txt`, redacted `junit.xml`), and
`results/RESULTS.md` with one row per step (passed / skipped / failed), the first line of every failure, any skip, and the
`-s` report lines. Strip host names, paths and IP addresses first, and check the logs.
