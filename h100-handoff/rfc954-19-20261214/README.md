# H100 handoff: Qwen3.8-27B GDN gates and Q/K L2 norm, RFC #954 row 19 (2026-12-14)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap), row 19 `gdn_gates_l2norm` (WS1, stage S1, one H100):
FP32 `g`, `beta` and the Q/K L2 norm with a pinned softplus form, bits equal to an executable specification,
batch-invariant. `main` and `test-qwen38-27b` have only the CPU reference. This change adds the CUDA kernel
(`csrc/cuda/linear_attn/gdn_gates_l2norm.cu`), a Triton port and tests at 16 q/k heads, 48 value heads, head dim 128.
No checkpoint. Nothing is imported from the open GDN PRs.

**Pinned here (a choice, stated plainly):** the §4 item 3 executable specification is not written yet, so this row
pins its own, in the kernel header and in `docs/operators/gdn-gates-l2norm.md`: L2 sum = per-lane left fold of
`x[j]^2, x[j+32]^2, ...` plus an xor butterfly 16..1, `y = x / sqrt(sum + 1e-6)`, `q` times `scale`; `softplus20 =
log1p(exp(x))` above/below 20 as in `docs/contracts/gdn.md` (`log(1 + exp(x))` would give 0 instead of 2.06e-9 at
x = -20); `g = -exp(A_log) * softplus20(a + dt_bias)`; `beta = 1 / (1 + exp(-b))`; `A_log` / `dt_bias` BF16 or FP16 widened
exactly. The reduction tree differs from the CPU reference's `R32`; the maintainers should confirm or replace it.

| Check | Test |
|---|---|
| CUDA bits equal the executable specification written in plain PyTorch (explicit FP32 ops in the pinned order): BF16 / FP32 / FP16 inputs, FP32 / BF16 / FP16 `A_log` and `dt_bias`; unnormalized path; extreme gate inputs (`a + dt_bias` of -30, 19.9, 25) | `tests/ops/linear_attn/test_gdn_gates_l2norm.py` |
| every row invariant to batch size, position and order; 64 single-token (rollout shaped) calls equal the packed call; no-grad and grad-enabled entries equal | same file |
| Triton within FP32 round-off of the specification (bits equal to CUDA reported); invalid arguments rejected | same file |
| difference from the CPU reference measured and reported (L2 and `g`); L1 size (8192 tokens) timed | same file |

**Missing, stated plainly**

* Forward only (the backward is row 21). The conv input of row 18 and the recurrence of row 20 are separate rows.
* Row 17 (projection layout) is not available, so inputs are synthetic `[T, 10240]`, `[T, 48]` tensors.
* "Training and rollout binding": this op has one entry, so the test compares the no-grad call, the grad-enabled call
  and single-token calls; there is no separate autograd binding before row 21.
* No ROCm / Ascend build of the new kernel was compiled.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit, `0a526ab5d55986f843cca18c1623fc0b6a3701e1`: `test-qwen38-27b` @ `893079928`
plus one commit (the row 19 change). There is no other base commit.

**Scripts:** use only these: `h100-handoff/rfc954-19-20261214/run.sh` and `tests/ops/linear_attn/test_gdn_gates_l2norm.py`.

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` (`python setup.py build_ext --inplace`); environment check | 1 H100 | 25 min |
| **S1** | the row 19 test file (16 tests) | 1 H100 | 10 min |
| **S2** | the other tests of `tests/ops/linear_attn` (state contract), regression check | 1 H100 | 10 min |

On B200 S1 took 8 s and S2 6 s. The cold build was not timed. Book 45 minutes on one card; memory is under 1 GiB.
If S0 fails, stop and report.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* Push only the results branch `handoff/h100-rfc954-19-results-20261214`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (tracebacks, `env.txt` and
  `build.log` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `0a526ab5d55986f843cca18c1623fc0b6a3701e1`; stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` must show almost no memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0 (`CUDA_HOME`
set to the toolkit that matches torch), Triton 3.7.1, `ninja` on `PATH`. `setup.py` targets the visible GPU's
architecture, so build on the H100 node itself. Compile caches are node-local and run-unique.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-19-20261214
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 0a526ab5d55986f843cca18c1623fc0b6a3701e1
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-19-20261214/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `build rc=0`; `capability (9, 0)`; `gdn_gates_l2norm True`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **16 passed**, no skips.
* S2: `0 failed`, `0 errors`; **35 passed**, 16 deselected, no skips.

A failure is not retried with other settings. Re-run only the failing test once with `-x -s` and keep both logs.

**What to read from the output** (printed with `-s`, informational): `[gates-triton-vs-spec]`, `[gates-triton-vs-cuda]`, `[gates-l2-vs-cpu-reference]`, `[gates-g-vs-cpu-reference]`, `[softplus-form]` and `[gates-l1]`.

**B200 dry run** (the same `run.sh`, one B200, warm build): S0 trees empty; S1 16 passed; S2 35 passed, 16 deselected.
`[gates-l1]`: CUDA 0.14 ms, Triton 0.15 ms for 8192 tokens. Triton vs spec max relative error 2.5e-7 (q), 2.3e-7 (k), 7.9e-7 (g), 7.2e-7 (beta); bits equal to CUDA 86.3 %. Against the CPU reference 15.0 % of k elements and 21.0 % of g elements differ (max relative 2.3e-7 on k).

## What only H100 can check

* that the CUDA kernel builds for sm_90 and stays bitwise equal to the executable specification there (the specification runs torch CUDA ops on the same card; the B200 run is sm_100a code and `expf` / `log1pf` library code is not assumed identical across architectures);
* that the Triton port holds the invariances with Triton 3.7.1 sm_90a codegen, and the L1 timing on H100.

## Return

Push to `handoff/h100-rfc954-19-results-20261214`: `results/S0/` (`env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`,
`tree-after.txt`, the redacted last 3 lines of `build.log`), `results/S1/` and `results/S2/` (`tests.txt`, redacted `junit.xml`), and
`results/RESULTS.md` with one row per step (passed / skipped / failed), the first line of every failure, any skip, and the
`-s` report lines. Strip host names, paths and IP addresses first, and check the logs.
