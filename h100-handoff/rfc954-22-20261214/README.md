# H100 handoff: Qwen3.8-27B GDN gated RMSNorm, RFC #954 row 22 (2026-12-14)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap), row 22 `gdn_gated_norm_out_proj` (WS1,
stage S1, one H100). The gated RMSNorm `w * norm(x) * silu(z)` of the Gated DeltaNet output (48 value
heads, head dim 128, plain weight, gate in FP32) is new: `main` and `test-qwen38-27b` have no gated norm.
This change adds a CUDA kernel (in `csrc/cuda/norm/rmsnorm.cu`, forward and a row-local backward), a Triton
port, and tests at the model size. No checkpoint.

**Arithmetic pinned here (a choice, stated plainly):** `y = ((x * rstd) * w) * silu(gate)`, everything in
FP32 with IEEE `expf`, one cast at the store. That is vLLM's `RMSNormGated` form. The HuggingFace module
rounds the normalized value to the input dtype before the weight multiply and differs in the last bit
(`[gated-norm-vs-hf-cast]` reports how often). Row 19's executable spec (§4 item 3) is not written, so this
cast point is for the maintainers to confirm.

| Check | Test |
|---|---|
| forward vs an FP64 golden (FP32 inputs and BF16 inputs); row-count, position and order invariance (bitwise) for CUDA and Triton; no-grad entry = grad entry; extreme inputs finite | `tests/ops/norm/test_gdn_gated_rmsnorm.py` |
| backward: dx, dW, dgate vs an FP64 autograd; dx and dgate row-invariant, dW repeatable and unchanged by zero-gradient padding rows anywhere | same file |
| gated norm then the 6144 -> 5120 `out_proj` (Triton det GEMM): one row alone equals the same row in 130, for CUDA and Triton norm | same file |
| CUDA vs Triton: FP32 round-off bound; bit equality is reported, not required | same file |

**Missing, stated plainly**

* The `out_proj` GEMM is qualified by row 10 (`gdn_out_proj`); this handoff only chains the Triton det GEMM
  after the norm. The SM90 det GEMM chain is not re-run here.
* No ROCm / Ascend build of the new kernel was compiled (the CUDA file is shared with ROCm; no ROCm host here).
* `dW` follows the caller's row order; invariance to token layout needs the canonical backward session (row 17
  scope), as for every raw dW in this roadmap.
* Row 22 depends on row 20; it is code-independent, and is tested here on its own.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`bf322ba19fb7cec129778cedc993f496ce7cf079`: `test-qwen38-27b` @ `893079928` plus one commit (the row 22 change).
There is no other base commit.

**Scripts:** use only these:

* `h100-handoff/rfc954-22-20261214/run.sh` (build, environment check, both pytest runs)
* `tests/ops/norm/test_gdn_gated_rmsnorm.py`

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `<RLK>` (`python setup.py build_ext --inplace`); environment check | 1 H100 | 25 min |
| **S1** | the row 22 test file (24 tests) | 1 H100 | 10 min |
| **S2** | the existing RMSNorm and VJP tests, which share `rmsnorm.cu` | 1 H100 | 10 min |

On B200 S1 took 9 s and S2 11 s. The cold build was not timed (ninja on `PATH` keeps it to a few
minutes). Book 45 minutes on one card; memory is a few hundred MiB. If S0 fails, stop and report.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* Push only the results branch `handoff/h100-rfc954-22-results-20261214`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute
  paths, IP addresses, PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>`
  or `<HOME>` (tracebacks, `env.txt` and `build.log` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `bf322ba19fb7cec129778cedc993f496ce7cf079`;
stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.
`<OUT>/S0/gpus-before.txt` must show almost no memory in use.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0
(`CUDA_HOME` set to the toolkit that matches torch), Triton 3.7.1, `ninja` on `PATH`. `setup.py` targets the
visible GPU's architecture, so build on the H100 node itself. Compile caches are node-local and run-unique.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-22-20261214
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect bf322ba19fb7cec129778cedc993f496ce7cf079
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-22-20261214/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `build rc=0`; `capability (9, 0)`; `rmsnorm_gated_forward`, `rmsnorm_gated_backward`, `rmsnorm_forward`,
  `rmsnorm_backward_dx`, `reduce_rows_fp32_left_fold` all `True`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **24 passed**, no skips.
* S2: `0 failed`, `0 errors`; **114 passed, 73 skipped**, 25 deselected. The skips are 72 x "rmsnorm_ascend kernel
  not compiled" and 1 x "two accelerators required"; any other skip is a finding.
* `test_registry_dispatches_rms_norm` is deselected: it fails on `test-qwen38-27b` without this change too (the
  registry returns the native op; open PR #747 is about that). It is a baseline failure, measured on B200 on the
  unmodified branch, and not part of this row.

A failure is not retried with other settings. Re-run only the failing test once with `-x -s` to see whether it
repeats, and keep both logs.

**What to read from the output** (printed with `-s`, informational, never a failure):

* `[gated-norm-vs-fp64] <family> <dtype> max_rel_err=...`: forward against the FP64 golden.
* `[gated-norm-bwd-vs-fp64] <family> <dtype> dx=... dw=... dgate=...`: backward against FP64 autograd.
* `[gated-norm-cuda-vs-triton] fp32 bits_equal=... max_rel=...`.
* `[gated-norm-vs-hf-cast] bf16 elements_differing=...`.

**B200 dry run** (the same `run.sh`, one B200, same code, warm build): S0 trees empty; S1 24 passed; S2 114 passed,
73 skipped, 25 deselected. Measured: forward error against FP64 1.3e-7 (FP32) and 2.0e-3 (BF16), for both
families; backward 1.4e-7 to 5.5e-7 (FP32) and 2.0e-3 to 2.3e-3 (BF16); CUDA vs Triton FP32 bits equal in 55.8 % of
elements, max relative difference 1.1e-7; BF16 elements differing from the HuggingFace cast point: 34.9 %.

## What only H100 can check

* that the CUDA kernel builds and runs for sm_90 and that every bitwise invariance (row count, position, order,
  padding rows) holds there. The B200 run is sm_100a code. H100 bits are not compared with B200 bits.
* that the Triton port holds the same invariances with Triton 3.7.1 sm_90a codegen.

## Return

Push to `handoff/h100-rfc954-22-results-20261214`:

* `results/S0/`: `env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`, `tree-after.txt` and the redacted
  last 3 lines of `build.log` (they are linker commands full of absolute paths: replace the paths first);
* `results/S1/` and `results/S2/`: `tests.txt` and `junit.xml` (redacted);
* `results/RESULTS.md`: one row per step with passed / skipped / failed counts, the first line of every failure,
  any skip not in the list above, and the `-s` report lines.

Strip host names, paths and IP addresses first, and check the logs.
