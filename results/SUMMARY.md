# Row 54 (Kimi K3.1 multi-update) on H100: results so far

One job, 2 nodes x 4 H100 94 GB (node-a, node-b). Each stage dir was written by `collect.py` of the handoff, unchanged.
Times are CET.

| Stage | Code | Result |
|---|---|---|
| F0 r1 | `f465c37b6` | `K31_54_F0_PASS` (11 min) |
| F0 r2 | `05e50750c` | `K31_54_F0_PASS` (4 min), rerun on the new handoff tip before S3 r2 |
| S1 r1 | `f465c37b6` | `K31_54_S1_PASS` (75 min) |
| S2 r1 | `05e50750c` | `K31_54_S2_PASS` (43 min) |
| S3 r1 | `f465c37b6` | not green: no summary. The strict cell started and the stage ran 58 min without finishing (the hang that `05e50750c`'s fail-fast is for). In `not-green-attempts/k31-54-s3-r1/`. |
| S3 r2 | `05e50750c` | not green: `K31_54_S3_FAIL`. Both cells (strict 06:08, native 06:24) stopped by the stage's fail-fast (rc 97): at the first `update_weights_from_tensor`, SGLang's `_stash_lora_tensors` (`tensor.clone()`) ran out of GPU memory (168 MiB asked, 21 MiB free). The first release / resume before it returned 200. In `not-green-attempts/k31-54-s3-r2/`. |
| S4 r1 | `05e50750c` | running; added later as a fast-forward commit. |

S3 third attempt waits for the owner's fix.
