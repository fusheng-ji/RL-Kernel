# H100 handoff: Qwen3.8-27B GDN packed causal conv1d, RFC #954 row 18 (2026-12-14)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap), row 18 `gdn_causal_conv` (WS1, stage S1, one H100):
width-4 depthwise conv over 10240 channels on packed sequences with a boundary-state bank in and out, CUDA forward.
`main` and `test-qwen38-27b` have only the token-at-a-time reference. This change adds the CUDA kernel
(`csrc/cuda/linear_attn/causal_conv1d.cu`), a Triton port and tests at the model size. No checkpoint. Nothing is
imported from the open GDN PRs.

| Check | Test |
|---|---|
| CUDA bitwise equal to `reference/linear_attn/causal_conv1d.py` run token by token on the device: BF16/BF16, BF16 cache with FP32 weights, FP32/FP32, no activation; lengths 0, 1, 2, 3, 4, 5, 37, 130; slot 0 and shuffled slots | `tests/ops/linear_attn/test_gdn_causal_conv1d_packed.py` |
| output and state invariant to the split position, to packing order and to the slot, for CUDA and Triton (bitwise) | same file |
| untouched slots and empty sequences keep their bits; invalid slots, cu_seqlens and activation are rejected | same file |
| 8192 tokens x 10240 channels (L1): runs, split-invariant at 1024, time reported | same file |
| Triton vs the reference: exact without silu, within a BF16 ulp with silu (bit equality reported) | same file |

**Missing, stated plainly**

* Forward only. The backward is row 21; the state lifecycle across a real rollout is row 23.
* Row 17 (projection layout) is not available, so the conv input is a synthetic packed `[T, 10240]` tensor.
* No ROCm / Ascend build of the new kernel was compiled.
* The reference is the single-token decode update; the packed prefill semantics here are that update applied token by
  token, which is what the CUDA test compares against.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit, `44fc4b5a24a61e82011333a7e5e6fe3acec6767b`: `test-qwen38-27b` @ `893079928`
plus one commit (the row 18 change). There is no other base commit.

**Scripts:** use only these: `h100-handoff/rfc954-18-20261214/run.sh` and `tests/ops/linear_attn/test_gdn_causal_conv1d_packed.py`.

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` (`python setup.py build_ext --inplace`); environment check | 1 H100 | 25 min |
| **S1** | the row 18 test file (15 tests) | 1 H100 | 10 min |
| **S2** | the other tests of `tests/ops/linear_attn` (state contract), regression check | 1 H100 | 10 min |

On B200 S1 took 8 s and S2 6 s. The cold build was not timed. Book 45 minutes on one card; memory is under 1 GiB.
If S0 fails, stop and report.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* Push only the results branch `handoff/h100-rfc954-18-results-20261214`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (tracebacks, `env.txt` and
  `build.log` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `44fc4b5a24a61e82011333a7e5e6fe3acec6767b`; stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` must show almost no memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0 (`CUDA_HOME`
set to the toolkit that matches torch), Triton 3.7.1, `ninja` on `PATH`. `setup.py` targets the visible GPU's
architecture, so build on the H100 node itself. Compile caches are node-local and run-unique.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-18-20261214
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 44fc4b5a24a61e82011333a7e5e6fe3acec6767b
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-18-20261214/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `build rc=0`; `capability (9, 0)`; `causal_conv1d_packed_forward True`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **15 passed**, no skips.
* S2: `0 failed`, `0 errors`; **35 passed**, 15 deselected, no skips.

A failure is not retried with other settings. Re-run only the failing test once with `-x -s` and keep both logs.

**What to read from the output** (printed with `-s`, informational): `[conv-l1] <family> <ms> ms for 8192 tokens x 10240`
and `[conv-triton-vs-reference] activation=... bits_equal=...`.

**B200 dry run** (the same `run.sh`, one B200, warm build): S0 trees empty; S1 15 passed; S2 35 passed, 15 deselected.
`[conv-l1]`: CUDA 0.73 ms, Triton 0.43 ms for 8192 tokens x 10240. Triton vs the reference bits equal: 1.00000 without
silu, 0.99999 with silu.

## What only H100 can check

* that the CUDA kernel builds for sm_90 and stays bitwise equal to the reference semantics there (the B200 run is sm_100a
  code; the expf and division behavior is the same IEEE-or-library code path but is not assumed);
* that the Triton port holds the invariances with Triton 3.7.1 sm_90a codegen, and the L1 timing on H100.

## Return

Push to `handoff/h100-rfc954-18-results-20261214`: `results/S0/` (`env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`,
`tree-after.txt`, the redacted last 3 lines of `build.log`), `results/S1/` and `results/S2/` (`tests.txt`, redacted `junit.xml`), and
`results/RESULTS.md` with one row per step (passed / skipped / failed), the first line of every failure, any skip, and the
`-s` report lines. Strip host names, paths and IP addresses first, and check the logs.
