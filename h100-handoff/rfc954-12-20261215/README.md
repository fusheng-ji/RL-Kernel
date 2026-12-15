# H100 handoff: Qwen3.8-27B per-head Q/K RMSNorm at D256, RFC #954 row 12 (2026-12-15)

## Why

RFC RL-Align/RL-Kernel#954 row 12 `qk_rmsnorm_d256` (WS1, stage S1, one H100): per-head Q/K RMSNorm at head
dim 256 (24 query heads, 4 KV heads) with the pinned weight form. The change is
`rl_engine/ops/attention/preprocess.py` (a `qk_rmsnorm_per_head` entry; a `zero_centered` flag on
`H100AttentionPreprocessor`, `RocmAttentionPreprocessor` and the Transformer Engine probe), the test file
`tests/ops/attention/test_qk_rmsnorm_d256.py` (44 tests), and a docs section. No new kernel: it runs row 09's
zero-centered RMSNorm kernels (CUDA and Triton) at hidden size 256. No checkpoint.

**Weight form (a choice, stated plainly):** `y = (x * rstd) * (1 + w)`, `1 + w` added in FP32 before the multiply
(`zero_centered=True`, the form row 02 / row 09 pin for Qwen3.8); `False` is the plain `w` of Qwen3-8B. Row 02's
text does not name the Q/K norm separately; this applies the row 09 form to it, for the maintainers to confirm.

| Check | Test |
|---|---|
| forward vs an FP64 golden; invariance to token count, token position, head position, head count (24 vs 4), layout (`[T,H,D]`, `[B,H,S,D]`, strided query slice of the packed `q_proj` output); the q-and-k entry = two separate calls; train entry = no-grad entry; `1 + w` cast point is FP32 (CUDA and Triton, both weight forms) | `tests/ops/attention/test_qk_rmsnorm_d256.py` |
| backward: dX row-local; dW repeatable, unchanged by zero-gradient padding rows anywhere, equal to the independent ascending-row left fold (CUDA), vs FP64 autograd; canonical-session dW invariant to chunking, order and shuffling | same file |
| Hopper only: `H100AttentionPreprocessor(zero_centered=True)` runs the `1 + w` norm then RoPE, differs from the plain preprocessor, and is batch invariant for 2-D positions (D = 128, the existing preprocess tests' size) | same file, 2 tests |

**Missing, stated plainly**

* The 2 Hopper-only preprocessor tests have **not run anywhere**: the B200 node cannot (they skip there).
  They are the part of this change only H100 can check.
* The Transformer Engine probe with `zero_centered_gamma` is not run (TE is not installed in the test environment;
  only its plumbing is unit-tested).
* No ROCm build or run.
* dW follows the token set (RFC #954 section 4 item 17); only the canonical session makes it layout-invariant.
* Row 12 depends on row 09, which is the open PR #1128: the pin below stacks on its head (`474dd6ff4`).

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`ee95357439ef65a6867ff69b1a203e8f93f7affb`: `test-qwen38-27b` @ `893079928` + the row 09 commit `474dd6ff4`
(PR #1128) + one row 12 commit. `run.sh` stops with exit 3 if `HEAD` is not this commit.

**Scripts:** use only these:

* `h100-handoff/rfc954-12-20261215/run.sh` (pin check, build, environment check, both pytest runs)
* `tests/ops/attention/test_qk_rmsnorm_d256.py`

## Resources

One H100 (memory stays far below 40 GiB), 32 CPU cores (`MAX_JOBS=32`), **step memory cap 256 GB**, `ninja` on
`PATH`.

| Task | What | Cap |
|---|---|---|
| **S0** | pin check; build `<RLK>` with `KERNEL_ALIGN_FORCE_SM90=1`; environment check | 25 min |
| **S1** | the row 12 test file | 10 min |
| **S2** | `tests/ops/attention/test_attention_preprocess.py` and `tests/ops/norm` (row 09 tests and the rest of norm) | 15 min |

Expected wall time 15 to 30 minutes. Hard budget **1.25 h on one H100 (1.25 GPU-hours)**: S0 + S1 + S2 at their
caps (50 min) plus the one allowed rerun of S0 (25 min). If S0 fails, stop and report; run S1 and S2 even if the
other fails.

## Rerun rule

* A test failure is a result: **no rerun, no other settings, no loosened check.**
* One rerun of the whole `run.sh` (new `<OUT>/run2`) only for a start-up failure outside the test arm
  (out-of-memory kill, build or cache error, import failure, node problem before any test started). Keep both
  logs and say why.

## Rules

* Clean tree before and after. The GPU is idle at start (`<OUT>/run/S0/gpus-before.txt`). Install nothing.
* Push only the results branch `handoff/h100-rfc954-12-results-20261215`.
* Redaction: nothing pushed may contain site, host or node names, user names, job ids, absolute paths, IP
  addresses, PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (pytest
  tracebacks and `junit.xml` print them).
* Commit with `git commit -s`. No AI attribution lines.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0, Triton
3.7.1, `ninja` on `PATH`, `CUDA_HOME` = the CUDA 13.0 toolkit, `LD_LIBRARY_PATH` without libcudart. If it differs,
say which. Build on the H100 node itself; compile caches are node-local and run-unique (`run.sh` sets them).

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-12-20261215
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect ee95357439ef65a6867ff69b1a203e8f93f7affb
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-12-20261215/README.md > <OUT>/README-rfc954.md
git show FETCH_HEAD:h100-handoff/rfc954-12-20261215/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected result

**S0:** `build rc=0`; capability `(9, 0)`; `_C` inside `<RLK>`; `rmsnorm_forward`, `rmsnorm_backward_dx`,
`rmsnorm_backward_dw`, `rmsnorm_backward_dw_fused` and `rope_apply_sm90` all `True`; `tree-before.txt` and
`tree-after.txt` empty.

**S1** (44 tests): expected **44 passed, 0 skipped, 0 failed.** On B200 the same file gives 42 passed, 2 skipped
(the 2 Hopper-only tests), 0 failed. The 42 include CUDA and Triton in both weight forms: Triton and CUDA bits
equal for all but a handful of elements; error against FP64 about 2.4e-3 to 3.2e-3 (forward), about 2e-3 to
2.7e-3 (backward). The 2 Hopper-only tests are new and untested: if one fails, report the assertion and first line
as a finding.

**S2** (194 tests): on H100 expect the **7 known `libnvrtc.so.12` failures** in
`tests/ops/norm/test_reproducible_norm.py` (a CUDA 13 torch wheel ships `libnvrtc.so.13`; fixed by RL-Align/RL-Kernel
#1149, which this pin does not contain), and otherwise only the known skips: 72 `rmsnorm_ascend kernel not compiled`,
1 `two accelerators required`. Counts are not known for H100 (the row 09 tests are new there): report them. Any
other failure or skip is a finding. B200 baseline for S2: 1 failure, `test_rms_norm.py::test_registry_dispatches_rms_norm`
(the registry returns the native op instead of `RMSNormCudaOp` on that GPU), which also fails on the unmodified
`test-qwen38-27b` + rows 08/10/11/24 tree on B200, so it is not caused by this change; on H100 it is expected to pass.

## What only H100 can check

* the 2 Hopper-only preprocessor tests (`rope_apply_sm90` is compiled only on Hopper builds);
* whether row 09's CUDA RMSNorm kernel keeps its invariances at D256 on sm_90a (B200 ran it as sm_100a);
* the registry dispatch test and the full norm directory on Hopper.

## Return

Push to `handoff/h100-rfc954-12-results-20261215`:

* `results/S0/`: `env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`, `tree-after.txt`, and a redacted
  `build-tail.txt` (last 3 lines of `build.log`, with every path replaced, or only the return code);
* `results/S1/` and `results/S2/`: `tests.txt` and `junit.xml` (redacted);
* `results/RESULTS.md`: one row per step with passed / skipped / failed counts, the first line of every failure,
  any skip not in the lists above, and the `-s` report lines (`[qknorm-vs-fp64]`, `[qknorm-cuda-vs-triton]`,
  `[qknorm-bwd-vs-fp64]`).

Strip site and host names, paths, job ids and IP addresses first, and check the logs.
