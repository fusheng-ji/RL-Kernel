# Staged reduce-scatter H1 diagnosis (D1, D2) on 1 x 4 H100

Handoff `62e4e85d9`; `<RLK6>` = `1196b3409` as built by H0 (no rebuild), `TRITON_CACHE_DIR` node-local. node-a of `<JOB_7>`,
one step holding its 4 GPUs, 2026-12-09 14:57 CET (about 1 min). D2 on the CPU from the files of the two rounds.

| Task | Result |
|---|---|
| D1 | both runs exit 0; first line `"staged": true`, `"capacity": 268435456`, `"chunk_rows": 2358` (`share` 9432). `uneven.txt` (ROWS 37727) and `even.txt` (ROWS 37728): 16 summaries each (4 variants plain / gemm / lora / sync x 4 ranks), every one `"mismatch": 0` and `"repeats_agree": true`; no mismatch line. |
| D2 | `calls/call0.pt` and `calls/call1.pt` differ between G1 (uneven SP) and H1 (staged RS) by file sha256 (`hashes.txt`). Per tensor (`tensors.txt`, `compare_calls.py`, CPU): call0's inputs are all equal; its outputs differ (video max_abs 0.1779, audio 0.0342); call1's inputs then differ (they follow call0's output) and so do its outputs (video 0.7336). The canonical logs: G1 call0 `video_bitwise true, audio_bitwise true, video_digest d10a4ce0…, max_abs_video 0.0`, call1 `… 984749c9…, 0.0`; H1 call0 `video_bitwise false, audio_bitwise false, video_digest d10a4ce0…, in_rollout_digests false, max_abs_video 0.1779`, call1 `… e2bbed38…, 0.8291`. H1's one-GPU replay of call0 gives G1's digest: the replay did not change, the 4-GPU rollout did. |

Note: D1's ranks print to one file, so several JSON summaries can share a line.
