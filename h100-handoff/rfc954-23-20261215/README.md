# H100 handoff: Qwen3.8-27B GDN state lifecycle, CUDA + Triton operators, RFC #954 row 23 (2026-12-15)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap), row 23 `gdn_state_lifecycle`: the conv and recurrent state
must be the same bytes whether a prompt is prefilled in one pass (trainer) or fed incrementally (rollout), replaying the
rollout state into a training pass must reproduce the response outputs and gradients, and slot reuse, padding and a weight
update must not corrupt state silently. The earlier row 23 H100 result (RL-Kernel results branch of 2026-12-14) ran
Triton operators of an older stack; this redoes it on the operators of rows 18-21 (CUDA and Triton), which are the ones
that will be merged into `test-qwen38-27b`. No checkpoint, synthetic tensors with the model geometry (16 QK heads, 48 V
heads, 128 / 128, conv width 4, 10240 conv channels). Nothing is imported from the open GDN PRs.

| Check (one run per backend: CUDA and Triton) | Test |
|---|---|
| state bytes (conv and recurrent) and outputs after a 1024-token prompt plus 76 decode tokens equal the single-pass rebuild at 6 boundaries (1024, 1025, 1026, 1041, 1088, 1100) | `tests/ops/linear_attn/test_gdn_state_lifecycle.py` |
| replaying the rollout state at the prompt boundary into a training pass gives bitwise the response outputs and the `dx`, `da`, `db`, `dv` gradients of the full pass (row 21 backward) | same file |
| a reused slot does not leak without a reset, and a stale state is detectable by its bits | same file |
| padding (empty) sequences and unused slots keep their bytes; input banks are not modified | same file |
| state built with old weights differs from a fresh one until the bank is reset; a reset bank equals a fresh bank | same file |

**Missing, stated plainly**

* Operator isolation only: the full-model run does not inject rollout state, and no real checkpoint or projection layout
  (row 17) is used.
* The gradient replay is bitwise because the checkpoint interval (16) divides the prompt length (1024), so the chunk
  boundaries coincide. The CUDA recurrence backward is bitwise independent of the interval (row 21); the Triton one was 0 apart in
  all measured cases but one (interval 1, FP32, 1e-7), so this test fixes the interval instead of relying on that.
* CUDA and Triton are each held to their own bits; the two are not compared bitwise.
* Rows 12 (waits on row 09) and the cuBLASLt N=48 probe are not part of this handoff.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit, `fbe39efddd8f2c43d4eafda09ab7cb13b1a77c1d`: `test-qwen38-27b` @ `893079928`
plus the row 18, 19, 20 and 21 code commits (merged) plus one commit (the row 23 test and a docs paragraph). There is no other
base commit. The build is the same sources as the row 21 handoff.

**Scripts:** use only these: `h100-handoff/rfc954-23-20261215/run.sh` and `tests/ops/linear_attn/test_gdn_state_lifecycle.py`.

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` (`python setup.py build_ext --inplace`); environment check | 1 H100 | 25 min |
| **S1** | the row 23 state-lifecycle tests (10 tests: 5 per backend) | 1 H100 | 10 min |
| **S2** | all other tests of `tests/ops/linear_attn` (rows 18-21, state contract) on the same build (114 tests) | 1 H100 | 10 min |

On B200 S1 took 9 s and S2 21 s. The cold build was not timed. Book 45 minutes on one card.

**Memory.** The build compiles 31 CUDA objects with `MAX_JOBS=32` (the default in `run.sh`; `MAX_JOBS=16 bash run.sh ...` halves
the peak). The row 21 build peaked at about 60 GiB of host memory and was killed by a 64 GB step cap, so give this step a memory
cap of 256 GB. GPU memory of the tests is a few GiB.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* One rerun at most, only for a start-up failure outside the arm (a killed build, a node that never became ready, an
  out-of-memory kill of the step itself), with the same SHA, `run.sh` and settings except the step memory. Keep the first
  attempt unedited with a `REASON.txt`. A failed test is never rerun with other settings.
* Push only the results branch `handoff/h100-rfc954-23-results-20261215`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (tracebacks, `env.txt` and
  `build.log` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `fbe39efddd8f2c43d4eafda09ab7cb13b1a77c1d`; stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` must show almost no memory in use. Two-node pairs are not needed: use one card.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0 (`CUDA_HOME`
set to the toolkit that matches torch), Triton 3.7.1, `ninja` on `PATH`. `setup.py` targets the visible GPU's
architecture, so build on the H100 node itself. Compile caches are node-local and run-unique.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-23-20261215
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect fbe39efddd8f2c43d4eafda09ab7cb13b1a77c1d
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-23-20261215/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `build rc=0`; `capability (9, 0)`; all seven listed `_C` functions `True`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **10 passed**, no skips.
* S2: `0 failed`, `0 errors`; **114 passed**, 10 deselected, no skips.

A failure is not retried with other settings. Re-run only the failing test once with `-x -s` and keep both logs.

**B200 dry run** (the same `run.sh`, one B200, warm build): S0 trees empty; S1 10 passed; S2 114 passed, 10 deselected.

## What only H100 can check

* that the state bytes at the boundaries, the rollout-state replay and the staleness checks hold with sm_90 CUDA code and
  Triton 3.7.1 sm_90a codegen (the B200 run is sm_100a, and library `expf` is not assumed identical across architectures).

## Return

Push to `handoff/h100-rfc954-23-results-20261215`: `results/S0/` (`env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`,
`tree-after.txt`, the redacted last 3 lines of `build.log`), `results/S1/` and `results/S2/` (`tests.txt`, redacted `junit.xml`), and
`results/RESULTS.md` with one row per step (passed / skipped / failed), the first line of every failure and any skip.
Strip host names, paths and IP addresses first, and check the logs.
