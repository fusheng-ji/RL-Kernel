# H100 handoff: Qwen3.8-27B strict D256 attention core, RFC #954 row 14 (2026-12-17)

## Why

RFC RL-Align/RL-Kernel#954 row 14 `attention_core_d256` (WS1, stage S1, one H100): strict causal attention at
Q24 / KV4 (GQA 6), head dim 256, paged KV, under new backend IDs, CUDA kernel plus Triton port
(`rl_engine/backends/shared/triton/attention/deterministic_attn_d256.py`). The CUDA kernel is new
(`csrc/cuda/attention/deterministic_attention_d256.cu`). No checkpoint; synthetic inputs.

**Arithmetic contract:** FP32 accumulators; QK dot with `d` ascending, times 1/16; keys by ascending logical
position in blocks of 64 with an online-softmax rescale; `out = O / Z` rounded to BF16 once. KV is gathered
through a page table. Backward recomputes P from the saved (max, sum). Details: `docs/operators/attention.md`.

**Missing, stated plainly**

* Nothing has run on Hopper. The B200 runs are sm_100.
* No ROCm build or run. No vLLM binding (row 39).
* The pin stacks on three open PRs that are not merged: row 09 (#1128), row 12 (#1162), row 13 (#1129). Row 14's
  own code does not depend on their results; the inputs are synthetic q / k / v.

**Code.** `<RLK>` is RL-Kernel at the parent of this handoff's commit,
`f2e549681d6fd8f2917d970caf43dad4bb5cb319`: `test-qwen38-27b` @ `893079928` + merges of #1162 `ee9535743` (which
contains #1128 `474dd6ff4`) and #1129 `0616962ae` + one row 14 commit. `run.sh` stops with exit 3 on another commit.

**Scripts:** use only `run.sh` and `measure.py` from this directory, and the tests in `<RLK>`.

## Resources

One H100, 32 CPU cores (`MAX_JOBS=32`), **step memory cap 256 GB** (builds have peaked near 60 GiB), `ninja` on
`PATH`. GPU memory stays below 10 GiB.

| Task | What | Cap |
|---|---|---|
| **S0** | pin check; build `<RLK>` with `KERNEL_ALIGN_FORCE_SM90=1`; environment check | 25 min |
| **S1** | the row 14 test file (58 tests) | 10 min |
| **S2** | `measure.py`: accuracy, CUDA vs Triton, L2 bit checks, latency and memory | 15 min |
| **S3** | attention tests, dispatch test, attention contract test | 15 min |

Expected wall time 15 to 30 minutes. Hard budget **1.5 h on one H100 (1.5 GPU-hours)**: the caps (65 min) plus
the one allowed rerun of S0 (25 min). If S0 fails, stop and report; run S1 to S3 even if an earlier one fails.

## Rerun rule

* A test failure is a result: **no rerun, no other settings, no loosened check.**
* One rerun of the whole `run.sh` (new `<OUT>/run2`) only for a start-up failure outside the test arm
  (out-of-memory kill, build or cache error, import failure, node problem before any test started). Keep both
  logs and say why.

## Rules

* Clean tree before and after. The GPU is idle at start (`S0/gpus-before.txt`). Install nothing.
* Push only the results branch `handoff/h100-rfc954-14-results-20261217`.
* Redaction: nothing pushed may contain site, host or node names, user names, job ids, absolute paths, IP
  addresses, PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>` (pytest
  tracebacks and `junit.xml` print them).
* Commit with `git commit -s`. No AI attribution lines.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds: torch 2.13.0+cu130, CUDA 13.0, Triton
3.7.1, `ninja` on `PATH`, `CUDA_HOME` = the CUDA 13.0 toolkit, `LD_LIBRARY_PATH` without libcudart. If it differs,
say which. Build on the H100 node itself.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-14-20261217
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect f2e549681d6fd8f2917d970caf43dad4bb5cb319
mkdir -p <OUT>
for f in README.md run.sh measure.py; do
  git show FETCH_HEAD:h100-handoff/rfc954-14-20261217/$f > <OUT>/$f
done
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected result

**S0:** `build rc=0`; capability `(9, 0)`; `_C` inside `<RLK>`; both `deterministic_attention_d256_*` `True`;
`tree-before.txt` and `tree-after.txt` empty.

**S1:** expected **58 passed, 0 skipped, 0 failed** (the B200 count). The test bounds are the same on both GPUs;
if one fails on Hopper, report the assertion as a finding.

**S2:** B200 reference. Accuracy at 200 tokens: forward max abs error against FP64 about 8e-7 (CUDA and Triton);
dQ / dK / dV errors about 7.5e-3 / 1.6e-2 / 3.1e-2, which is the final BF16 rounding of the largest elements.
CUDA vs Triton: about 99.99% of BF16 outputs equal (reported, not a pass condition). At 8192 and 32768 tokens both
`bitwise:` lines must print `True`. CUDA prefill / decode / forward+backward at 8192 tokens: 120 / 1.8 / 433 ms; at
32768: 1893 / 7.8 / 6846 ms. Triton at 8192: 1922 / 6.2 / 21516 ms. H100 numbers are not known: report them.

**S3:** B200 gives 996 passed, 186 skipped, 2 failed. The 2 failures are
`tests/runtime/test_attention_dispatch.py::test_registered_backend_resolves_with_provenance` and
`::test_implementation_kind_policy_filters_without_marking_fallback`, and both fail the same way on the pin's
base without the row 14 commit. Counts on H100 may differ (Hopper-only tests run there): report them. Any other
failure is a finding.

## What only H100 can check

* the D256 kernels compiled for sm_90a: all invariance cases, the L2 bit checks and the backward determinism;
* Hopper latency and peak memory, against native SDPA.

## Return

Push to `handoff/h100-rfc954-14-results-20261217`:

* `results/S0/`: `env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`, `tree-after.txt`, and a redacted
  `build-tail.txt` (last 3 lines of `build.log` with every path replaced, or only the return code);
* `results/S1/`, `results/S3/`: `tests.txt` and `junit.xml` (redacted); `results/S2/measure.txt` (redacted);
* `results/RESULTS.md`: one row per step with passed / skipped / failed counts, the first line of every failure,
  any failure not listed above, and the `measure.txt` accuracy, bit-check and latency lines.
