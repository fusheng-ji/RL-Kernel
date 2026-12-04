# H100 results: RFC #642 Task 46 round 2 (Triton attention pinned), handoff `553df153a`

Run 2026-12-04 (01:10-01:29 CET) on node-a of `<JOB_6>` (one node step, 2 H100, 16 cores, 128 GB, 1 h 30 min; the
node held by this job only), launched as in the README: the miles image read only, `<SGL>` = `297e54fd…` in front
through `PYTHONPATH`, `TPS="1 2"`, a new `<OUT>`; round 1's `<A>`, `<B>`, `<SGL>`, `<FIX>`, `<CKPT>` reused (S1 and the
build skipped). Nothing installed, no file changed, not rerun. Copied with the README's `redact.sh` (0 leftover lines,
0 binary files, `binaries.sha256` empty) plus our own pass (host names, job id, paths).

## Must hold

| Item | Result |
|---|---|
| S0 | torch `2.14.1+cu130`, 2 x H100, `A` = `3a1675b4a…`, `B` = `8b2098047…`, `SGL` = `297e54fd…`; status lines empty before and after |
| S1 | `fixture.json` as round 1 (reused slice) |
| S2 | `_C available True`; `tests-A.txt` `39 passed, 3 skipped`; `tests-B.txt` `42 passed` |
| Gate preflight | `imported_from_overlay: true`, digest `8a300d05…`, `refusal: null` (`S3/preflight-gate.txt`) |
| Engine preflight | `engine_started: true`, `full_attn_backend_class` `TritonAttnBackend`, readback clean |
| S3 | all 19 runs `rc=0`, `checks.pass` true, no `missing.txt` |
| Attention backend | every rank of every non-refused run: `TritonAttnBackend` (28 of 28 entries) |
| `batch_repeat` | 64/64 bitwise in every non-refused run |
| TP2 | `capture_identical_across_ranks` true in all 7 non-refused TP2 runs |
| Strict refusals | `tp*-strict`: `strict mode needs an RL-Kernel operator` + `gdn_recurrence (Task 23, 24`; `tp*-strict-gdn`: + `projection (Task 12` |
| Image gate | `tp1-observe-image-sglang` refused: `is not a validated revision` |
| **Forwards** | **48 per rank in every non-refused run** (TP1 and TP2), where the README expects 49 (the B200 reference `reference/b200-summary.json` has 49). `implementations` counts equal B200 in every run; readback clean on every rank |

## Reported, against `reference/b200-summary.json`

- 2,337 summary values equal B200, 184 differ. Besides the forward count (and the per-site call counts that follow
  from it), the differences are:
  - `gdn_extend_kernel_class`: `FlashInferGDNKernel` on H100, `TritonGDNKernel` on B200 (SGLang's own choice);
  - `batch_vs_single` (request 0 alone vs in the batch of 4): 0 of 16 bitwise rows where B200 has 16 (`same_tokens`
    false);
  - `capture_vs_sglang` `max_abs_diff` 0.0288 vs 0.0297 (B200), and the run `seconds`.
