# H100 results: RFC #642 Task 46, SGLang rollout adapter for Qwen3.6 (handoff `50aee589c`) — **not green**

Run 12-03 on node-a of `<JOB_6>` (one node step with 2 H100, 16 cores, 128 GB, 1 h 30 min; the node held by this
job only), launched as in the README: the miles Inkling-2 image (`miles-inkling2-mini.sqsh`, read only, home not
mounted), `<SGL>` = `sgl-project/sglang` `297e54fd…` full checkout in front through `PYTHONPATH`, `TPS="1 2"`, a short
node-local `TMPDIR`. Nothing installed, no file changed, not rerun.

## Where it failed

**S3, every one of the 19 engine runs (TPS=1: 10, TPS=2: 9): the SGLang engine never started** (`engine_returncode`
-9, `checks.engine_started` false, `checks.pass` false; `S3/summary.json`, `not-green-attempts/T46-S3-engines-did-not-start/`).
S0, S1 and S2 passed.

| Stage | Result |
|---|---|
| S0 | torch `2.14.1+cu130`, 2 x H100 visible (`0,1`), `A` = `3a1675b4a…`, `B` = `8b2098047…`, `SGL` = `297e54fd…`; both status lines empty before and after |
| S1 | `fixture.json` equals `reference/b200-fixture.json` (405 tensors, `tensor_names_sha256` `92509ac7…`, `model_safetensors_sha256` `c407f1df…`) |
| S2 | `build rc=0`, `_C available True`; `tests-A.txt` `39 passed, 3 skipped`; `tests-B.txt` `42 passed` |
| S3 TPS=1 | observe, partial, strict, observe-splitproj, observe-nooverlap, observe-noradix, partial-gdn, partial-gdn-nooverlap, strict-gdn, observe-image-sglang: all `rc=1`, no engine started |
| S3 TPS=2 | observe, partial, strict, observe-splitproj, observe-nooverlap, observe-noradix, partial-gdn, partial-gdn-nooverlap, strict-gdn: all `rc=1`, no engine started |

**"Must hold" items not met:** every run has `checks.pass` false; so none of the per-run checks could be measured
(readback, 49 forwards, 59/61 sites, `implementations`, `batch_repeat` 64/64, TP2 `capture_identical_across_ranks`);
the strict runs did not reach the adapter's refusal (no `strict mode needs an RL-Kernel operator` /
`gdn_recurrence (Task 23, 24…` / `projection (Task 12…`); `tp1-observe-image-sglang` was not refused with
`source digest 17e5b35b… is not a validated revision` (its engine stopped earlier, see below).

**Last lines of the error** (the same in every run with `<SGL>`, `job.log`):

```
  File "<SGL>/python/sglang/srt/layers/attention/attention_registry.py", line 251, in create_flashattention_v3_backend
    return FlashAttentionBackend(runner)
  File "<SGL>/python/sglang/srt/layers/attention/flashattention_backend.py", line 282, in __init__
    from sgl_kernel.flash_attn import (
ModuleNotFoundError: No module named 'sgl_kernel.flash_attn'
Received sigquit from a child process. It usually means the child failed.
```

On SM90, SGLang `297e54fd` chooses the FlashAttention-3 attention backend, which needs `sgl_kernel.flash_attn`; the
image's `sglang-kernel` 0.4.11 has no such module. The image-gate run (the image's own SGLang) stops the same way
one step later: `ModuleNotFoundError: No module named 'sgl_fa3'`.

**Environment note:** `pip list` in the image (`S0/env.txt`) shows `sglang 0.5.24.dev105+g6840aa6` at
`/sgl-workspace/sglang/python`, `sglang-kernel 0.4.11`, `flashinfer-python 0.7.2`, torch `2.14.1+cu130`, triton
3.8.0, transformers 5.19.0, while the README describes the image's SGLang as `99f0be56`. The image file is the one
imported for the 2026-11-26 miles round.

Files: `S0/` (`env.txt`, `status-after-*.txt`), `S1/` (`fixture.json`, `slice.log`), `S2/` (`build.tail.log`,
`so.sha256`, `c_check.txt`, `tests-A.txt`, `tests-B.txt`), `S3/summary.json` (no `missing.txt` was written),
`job.log`, `fetch.sha256`, `not-green-attempts/T46-S3-engines-did-not-start/` (`REASON.txt`, every run's `run.json`
and `engine-request.json`). Redacted with the README's `redact.sh` (0 leftover lines) and our own pass.
