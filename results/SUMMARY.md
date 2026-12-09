# Row 54 (Kimi K3.1 multi-update) on H100

One job, 2 nodes x 4 H100 94 GB (node-a, node-b). Each stage dir was written by `collect.py` of the handoff, unchanged.
Times are CET.

| Stage | Code | Result |
|---|---|---|
| F0 r1 | `f465c37b6` | `K31_54_F0_PASS` (11 min) |
| F0 r2 | `05e50750c` | `K31_54_F0_PASS` (4 min), rerun on the new handoff tip before S3 r2 |
| S1 r1 | `f465c37b6` | `K31_54_S1_PASS` (75 min) |
| S2 r1 | `f465c37b6` | `K31_54_S2_PASS` (43 min) |
| S3 r1 | `f465c37b6` | not green: no summary. The strict cell started and the stage ran 58 min without finishing (the hang that `05e50750c`'s fail-fast is for). In `not-green-attempts/k31-54-s3-r1/`. |
| S3 r2 | `05e50750c` | not green: `K31_54_S3_FAIL`. Both cells (strict 06:08, native 06:24) stopped by the stage's fail-fast (rc 97): at the first `update_weights_from_tensor`, SGLang's `_stash_lora_tensors` (`tensor.clone()`) ran out of GPU memory (168 MiB asked, 21 MiB free). The first release / resume before it returned 200. In `not-green-attempts/k31-54-s3-r2/`. |
| F0 r3 | `d1b85ee91` | `K31_54_F0_PASS` (3 min), 12-09 14:57 CET, rerun with a new TAG on the S3 third-attempt tip |
| S4 r1 | `f465c37b6` | `K31_54_S4_PASS` (40 min), 12-09 14:15-14:56 CET; readback complete and fallback-free on both sides |
| S3 r3 (`s3n2`) | `d1b85ee91` | not green: `K31_54_S3N2_FAIL`, 12-09 15:00-16:18 CET (77 min, step rc 0), 2 nodes, rollout TP4 over both. Only `n2-l13-strict-sc-u3.readback_strict` failed; the other 12 gates are ok (updates 3/3, checker accepted; no out-of-memory). The readback has the trainer side only: on the rollout side (8 ranks, 19 records each, none `complete`), the records before the first weight update count strict calls, and from the first update on (`weight_version` 1 -> 100 -> 199 -> 298 -> 397) each record shows 0 strict calls for every op and the ledger restarts at 1 forward. In `not-green-attempts/k31-54-s3n2-r3/` (`readback-summary.json` there; the per-process `readback/*.jsonl` are kept locally). |

S3 r3 waits for the owner's reading of the rollout readback.
