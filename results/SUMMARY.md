# miles H2 H100 probe (JOB_X)

Gate: FAIL b3 (round 3, 2026-11-28); round 4: H2n r4 done (all variants PASS, V0 included); **b4 PASS** with NCCL_P2P_PXN_LEVEL=0 (2026-11-28T16:41Z); **H3 PASS** (17:42Z); **H4 trainer PASS** (21:36Z); **H4 SGLang PASS** (21:52Z); **H5a PASS** (23:46Z, steps 1-9 mean 612.9 s); **H5b PASS** (01:41Z, 617.4 s); H8 and H6 after the maintenance; round 1: 2026-11-27T19:32:36Z FAIL b,c,d; **H6: other gates pass; live checksum for only 3 of 4 exports (no weight sync after `hf/99`), so not passed by the README** (2026-12-08 11:01 CET, 100 steps, train rc 0, no NaN, exports 32/65/98/99; accepted by the owner, no rerun); **H7 PASS** (2026-12-08 16:14 CET; sync_compare 0 differ on exports 0–2); H8 r1 DONE (17:19 CET)

- **a** (TP1 0.55): engine start failed, hybrid state cache negative; train rc=124; no perf 0.
- **b** (TP1 0.80): engines OK; one perf 0; NCCL ALLTOALL watchdog timeout at seq 881; train rc=1; peaks ~94 GiB/GPU.
- **c,d** (TP2): SGLang `Inkling2 tensor parallelism requires NVLink multicast`; no perf 0.
- **b3** (round 3, TP1 0.80, same setting as b, with hang diagnostics): **FAIL, same hang as b.** Rollout done (`perf 0:`), no trainer ` - step 0: {` line, train rc=1. Details below.

No other settings tried; no offload (README §H2). H2 failed, so H3–H7 not run (README: stop and report).

## Round 4 H6, 100 steps with exports, `TAG=r0` (2026-12-07 22:26 – 2026-12-08 11:01 CET)

H6: other gates pass; live checksum for only 3 of 4 exports (no weight sync after `hf/99`), so not passed by the README.

Gate (README): `train rc=0` yes; 100 trainer ` - step N: {` lines (0–99) yes; no NaN yes; no OOM; four exports (`hf/32`, `hf/65`, `hf/98`, `hf/99`, 50 GB each) on disk yes; same `per_engine_checksum` on all 8 engines within each of the first three exports yes. "Each `live_node*.json` has entries for 4 exports": **no**. `live_node0.json` / `live_node1.json` have 12 entries each = exports 0, 1, 2 (after `hf/32`, `hf/65`, `hf/98`) x 4 engines per node; there is no live-engine checksum for `hf/99`.

Cause (in the handoff gate itself): `sidecar_checksum.py` checks the live engines after each export, but export 99 is written after the last step; no rollout and no weight sync follow it, so no live checksum can exist for it. The owner accepted H6 as it is; no rerun.

Deviations: (1) the H6 verdict code only checks for at least 4 entries in each `live_node*.json`, not entries for 4 exports as the README says, so its verdict file says PASS although the README gate is not met. (2) The first verdict file was empty: the verdict code had a backslash inside an f-string (SyntaxError on Python 3.10) and read `train.log` from the run directory, while H6 writes it under `run/`. The code was fixed and the verdict re-evaluated on the same outputs (no rerun). (3) `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, as since round 4.
Setting as H5: SGLang TP1, memory fraction 0.80, EP8.

Curve (`perf/step_time` from the trainer `perf N:` lines, reward/KL/abs diff per step):

| | steps 0–9 | steps 1–9 | steps 90–99 | B200 first / last 10 |
|---|---|---|---|---|
| step time, s | 663.6 | 618.6 | 349.8 | – |
| rollout time, s | 379.5 | 374.4 | 159.7 | – |
| actor train time, s | 167.2 | 165.3 | 122.1 | – |
| response length, mean tokens | 2943 | 2958 | 1511 | – |
| raw reward | 0.544 | 0.540 | 0.855 | 0.542 / 0.857 |
| train-rollout logprob abs diff | 0.01445 | 0.01444 | 0.01469 | 0.01441 / 0.01488 |
| train-rollout KL | 8.10e-4 | 8.12e-4 | 1.01e-3 | – |

100 steps: 12.50 h of step time (about 12 h 35 min wall); KL 93 of 100 steps in 0.7–1.2e-3 (min 6.98e-4, max 1.33e-3; B200: 94 of 100).

Files: `H6/run100-r0/` (`train.log`, `h100_config.txt`, `gpu_mem_node*.csv`, `gpu_check_node*.txt`, `ray_gpus.txt`, `nccl_env_node*.txt`, `live_node*.json`, `sglang_metrics_node*.jsonl`, the job log, the verdict file as the code wrote it); `extra/h6-exclusive-check.txt`. Not sent (README): `run/dump` (4.0 GB), `run/hf/*` (4 x 50 GB), `run/ckpt`, `ray_logs/`, `ray_logs_node1/`. `fr/` was empty. H7 and H8 follow.

## Round 4 H7 drift localization, `TAG=r0` (2026-12-08 15:42–16:14 CET)

**H7 PASS.** Fresh SGLang on the exports, 1 node (`h7_fresh.sh`, 15:42–16:05 CET, exit 0, verdict `PASS`), then the trainer replay with the original weights on rollout 99, 2 nodes (`h7_replay.sh … h6_run100-r0/run/dump 99`, 16:05–16:14 CET, `train rc=0`, trainer ` - step 0: {` line present, verdict `DONE`). Both ran as the README gives them, on the H6 holder; only this job was on the nodes and the H7 step was the only one (`extra/h7-fresh-r0-exclusive-check.txt`, `extra/h7-replay-r0-exclusive-check.txt`). Setting as H5/H6: SGLang TP1, memory fraction 0.80, EP8, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`.

Gates (README):
- every `<name>.pt` exists: yes, all 5 (`w32_r33`, `w65_r66`, `w98_r99`, `orig_r0`, `orig_r99`; 256 samples scored each);
- `orig_r0_checksum.json` `per_engine_checksum` equals `orig_r99_checksum.json`: **yes**;
- `sync_compare.py` (in H8 r1, `H8/report-r1/h7_sync_compare.json`): `all_equal` true for exports 0, 1, 2; 8 engines each, 574 of 574 tensors matched, 0 differ. So the live engines held the weights the trainer exported; the main-finding case did not occur.

**2 x 2 table** (from `H8/report-r1/h7_*.json`; token-weighted mean |d| of the log-probs, overall and per |trainer logprob| bucket, the buckets of `cmp_points.py`; 256 of 256 samples matched in every cell):

| cell | pair | tokens | overall | <1e-4 | 1e-4–1e-2 | 1e-2–0.1 | 0.1–0.5 | 0.5–1 | 1–2 | ≥2 |
|---|---|---|---|---|---|---|---|---|---|---|
| original x data 0 | trainer vs fresh prefill | 717677 | 0.01558 | 1.63e-06 | 0.000279 | 0.00351 | 0.0142 | 0.0286 | 0.0441 | 0.0756 |
| original x data 0 | trainer vs live decode | 717677 | 0.01558 | 1.64e-06 | 0.000279 | 0.00349 | 0.0141 | 0.0287 | 0.0443 | 0.0754 |
| original x data 0 | live decode vs fresh prefill | 717677 | 0.01435 | 1.59e-06 | 0.000258 | 0.00323 | 0.0131 | 0.0262 | 0.0408 | 0.0696 |
| original x data 99 | trainer vs fresh prefill | 284071 | 0.01557 | 1.22e-06 | 0.0003 | 0.00381 | 0.0159 | 0.0327 | 0.0503 | 0.0885 |
| late (`hf/98`) x data 99 | trainer vs live decode | 284071 | 0.01582 | 1.21e-06 | 0.000348 | 0.00441 | 0.0183 | 0.0378 | 0.0565 | 0.0964 |
| late (`hf/98`) x data 99 | trainer vs fresh prefill | 284071 | 0.01591 | 1.29e-06 | 0.000346 | 0.00442 | 0.0183 | 0.0378 | 0.0581 | 0.0958 |
| late (`hf/98`) x data 99 | live decode vs fresh prefill | 284071 | 0.01446 | 1.22e-06 | 0.000312 | 0.00393 | 0.0165 | 0.0344 | 0.0526 | 0.0875 |
| `hf/32` x data 33 | trainer vs live decode | 534438 | 0.01408 | 1.37e-06 | 0.000316 | 0.00399 | 0.0167 | 0.0343 | 0.0538 | 0.0912 |
| `hf/32` x data 33 | trainer vs fresh prefill | 534438 | 0.01414 | 3.47e-06 | 0.000315 | 0.00401 | 0.0169 | 0.0342 | 0.0536 | 0.092 |
| `hf/32` x data 33 | live decode vs fresh prefill | 534438 | 0.01295 | 3.42e-06 | 0.000298 | 0.00373 | 0.0155 | 0.0314 | 0.0492 | 0.0838 |
| `hf/65` x data 66 | trainer vs live decode | 475455 | 0.01763 | 1.63e-06 | 0.000348 | 0.00439 | 0.018 | 0.0373 | 0.0571 | 0.0949 |
| `hf/65` x data 66 | trainer vs fresh prefill | 475455 | 0.01758 | 1.73e-06 | 0.000349 | 0.00443 | 0.0182 | 0.0371 | 0.0573 | 0.094 |
| `hf/65` x data 66 | live decode vs fresh prefill | 475455 | 0.01610 | 1.62e-06 | 0.000317 | 0.00404 | 0.0165 | 0.0338 | 0.0523 | 0.0867 |

| change per bucket vs original x data 0 (same pair) | <1e-4 | 1e-4–1e-2 | 1e-2–0.1 | 0.1–0.5 | 0.5–1 | 1–2 | ≥2 |
|---|---|---|---|---|---|---|---|
| original x data 99, trainer vs fresh prefill | -25% | +7% | +8% | +12% | +14% | +14% | +17% |
| late x data 99, trainer vs fresh prefill | -21% | +24% | +26% | +29% | +32% | +32% | +27% |
| late x data 99, trainer vs live decode | -26% | +25% | +26% | +29% | +32% | +28% | +28% |
| late x data 99, live decode vs fresh prefill | -23% | +21% | +22% | +27% | +31% | +29% | +26% |

Reading:
- original x data 99 against original x data 0 (same weights, other data): +7% to +17% per bucket above 1e-4 (B200: +6% to +17%). The overall value stays the same (0.01557 vs 0.01558) because rollout 99 has more tokens in the most confident bucket (41% vs 32%), where |d| is about 1e-6.
- late x data 99 against original x data 0: +24% to +32% per bucket above 1e-4 for trainer vs fresh prefill (B200 late x data 99: +19% to +29%); trainer vs live decode is almost the same (+25% to +32%).
- the fresh-prefill pair on the late weights, live decode vs fresh prefill (both SGLang, same `hf/98` weights, no trainer in the pair), rose +21% to +31% per bucket above 1e-4 against the same pair on original x data 0.
- the bucket below 1e-4 falls 21% to 26% in every comparison; its values are about 1e-6.
- `orig_r99` also has `trainer_vs_live_decode` = 0.148 overall: there the trainer has the original weights and the live decode of rollout 99 had the step-98 weights, so the pair compares different weights; the README does not list it for this cell.

Files: `H7/fresh-r0/` (the five `<name>.log`, `<name>_checksum.json`, `gpu_mem_node0.csv`, `gpu_check_node0.txt`, the job log, the verdict file, `pt-sha256.txt`); `H7/replay-r0/` (`r99/train.log`, `r99/h100_config.txt`, `gpu_mem_node*.csv`, `gpu_check_node*.txt`, `ray_gpus.txt`, `nccl_env_node*.txt`, `sglang_metrics_node*.jsonl`, the ray head/worker logs, the job log, the verdict file). Not sent (README: no dumps, no `ray_logs/`): the five fresh-score `<name>.pt` (5–13 MB each; path, bytes and sha256 in `H7/fresh-r0/pt-sha256.txt`, kept on the cluster), `r99/dump` (51 MB), `data_99/` (a symlink to the H6 rollout 99), `ray_logs/`, `ray_logs_node1/`. `fr/` was empty.

## Round 4 H8 analysis, `TAG=r0` (2026-11-29 06:39–06:41Z, 1 node, interim)
- `h8_analyze.sh` as handed off, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, on node-a of `<JOB_3>`; only this job was on both nodes, and the step was the only one (`extra/h8-exclusive-check.txt`). Exit 0, verdict `DONE` (the wrapper's verdict for H8 is the exit code only).
- H6 and H7 have not run yet; they are planned for after the maintenance. So this H8 is an interim summary of H2–H5 only:
  - filled: `h2_probe_summary.json`, `h3_consistency.json`, `h4_probe_r3.txt`, `h4_probe_top.txt`, `h4_replay_bitwise.txt` (768 / 768 files, same set; `train_log_probs`, `old_log_probs`, `advantages`, `rollout_log_probs` each `0/2289460 differ`), `run10_{a,b}_{curve,perf}.json`, `sglang_{default,deterministic}.json`;
  - empty or `nan`, because their inputs do not exist yet: `run100_summary.txt`, `run100_drift.txt` (0 samples, `nan` at every row), `run100_drift_rows.pt`, and the six `h7_*.json` (0 bytes; not committed, since an empty file is not valid JSON: `h7_orig_r0`, `h7_orig_r99`, `h7_sync_compare`, `h7_w32_r33`, `h7_w65_r66`, `h7_w98_r99`). The log shows the matching `FileNotFoundError`s for `h6_run100-r0/run/train.log`, `report/run100_curve.json` and the `h7_fresh-r0` / `h7_replay-r0` points.
- H8 is to be rerun after H6 and H7.
- **Files:** `H8/report-r0/` (the report directory as written, without the six empty `h7_*.json`), `H8/h8_analyze-r0.log`, `H8/h8_analyze-r0_verdict.txt`.

## H8 analysis, `TAG=r1` (2026-12-08 17:16–17:19 CET, 1 node), after H6 and H7
- `h8_analyze.sh` as handed off, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, on node-a of the H6/H7 holder, right after W2 ended there; this job was the only one on both nodes and the step the only one (`extra/h8-r1-exclusive-check.txt`). Exit 0, verdict `DONE` (`H8/h8_analyze-r1_verdict.txt`).
- `h8.env` now names H6 (`h6_run100-r0`, 100 steps) and H7 (`h7_fresh-r0`, `h7_replay-r0`) in addition to H1–H5.
- **r0 vs r1.** r0 (11-29) ran before H6 and H7 existed: its `run100_*` files had no rows (`run100_drift_rows.pt` an empty list, `run100_summary.txt` empty, every `run100_drift.txt` value NaN) and the six `h7_*.json` were empty (not sent). r1 replaces that with real data; r0 stays as it was pushed. The 11 files that do not depend on H6/H7 (`h2_probe_summary.json`, `h3_consistency.json`, `h4_*`, `run10_*`, `sglang_*`) are byte-identical in r0 and r1.
- **r1 contents** (`H8/report-r1/`, all 23 files as written):
  - `run100_summary.txt`: reward first/last 10 steps 0.544 / 0.855 (max 0.953 at step 99), no NaN in any series; step time first/last 10 663.6 / 349.8 s; steps 0–9 618.6 s mean, 1224 tok/s.
  - `run100_drift.txt` and `run100_drift_rows.pt` (25,600 rows; 5,269,481 bytes, copied byte for byte, sha256 `482ecba4ca011117e496317422964cf6d6fcabe5869df2ea297c6dc61c241e2b` before and after the copy): token-weighted drift 0.0150 (first) / 0.0171 (last).
  - `h7_sync_compare.json`: exports 0–2 (fresh `w32_r33`, `w65_r66`, `w98_r99`), 8 engines each, same-engine checksum true, 574 of 574 tensors, 0 differ, no error.
- **Files:** `H8/report-r1/`, `H8/h8_analyze-r1.log`, `H8/h8_analyze-r1_verdict.txt`, `extra/h8-r1-exclusive-check.txt`.

## Round 4 H5b, 10 steps, `TAG=b` (2026-11-28 23:47 – 2026-11-29 01:41Z)

**PASS:** `train rc=0`, the trainer lines ` - step 0: {` to ` - step 9: {` are all there, and there is no OOM. The run used `h100.env` and `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, and the exclusivity check passed (`extra/h5b-exclusive-check.txt`).

`perf/step_time` per step, in s: 891.8 (step 0), 664.7, 669.7, 564.1, 682.0, 663.5, 521.4, 660.4, 530.4, 600.4. **The mean over steps 1–9 is 617.4 s.**

Means over steps 1–9, in s: rollout 371.3, train 213.7, actor train 165.2, update weights 15.1.

Per step:
- `train_rollout_logprob_abs_diff` 0.0132–0.0156;
- `rollout/raw_reward` 0.43–0.69.

Peak GPU memory: 95272 MiB on node-a and 95104 MiB on node-b.

**Noise line (H5a vs H5b, steps 1–9):** 612.9 vs 617.4 s, a difference of 4.5 s (0.7 %). B200: 219.8 / 223.2 s.

**H6 estimate (README: 100 × the H5 mean step time + 4 exports):** 100 × 615.2 s = 17.1 h, plus 4 exports (about 2 min each on B200), is about 17.2 h. With the reviewer's rule (H5 mean × 100 + 1 h) it is 18.1 h, below 24 h, so H6 gets `--time=24:00:00` in its own allocation. H6 does not fit before the cluster maintenance (2026-11-30 06:30 local to 2026-12-02 17:00), so it runs after it.

## Round 4 H5a, 10 steps, `TAG=a` (2026-11-28 21:52–23:46Z)

**PASS:** `train rc=0`, the trainer lines ` - step 0: {` to ` - step 9: {` are all there, and there is no OOM. The run used `h100.env` and `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0` (both `nccl_env_node*.txt`), and the exclusivity check passed before the start (`extra/h5a-exclusive-check.txt`).

`perf/step_time` per step, in s: 926.4 (step 0, warm-up), 626.8, 676.1, 571.2, 660.3, 663.4, 521.8, 610.3, 566.3, 620.1. **The mean over steps 1–9 is 612.9 s.** The step times span 522–676 s, a spread of about ±8 % (standard deviation 7.9 % of the mean; B200: 1.5 %). Most of it comes from the rollout, whose time follows the response length and its long tail: for example, step 6 has 2725 tokens and a 287 s rollout, and step 4 has 3179 tokens and 412 s. The noise line is still the difference of the H5a and H5b means.

Means over steps 1–9, in s: `perf/rollout_time` 364.7, `perf/train_time` 213.2, `perf/actor_train_time` 164.9, `perf/update_weights_time` 17.9.

Per step:
- `train_rollout_logprob_abs_diff` 0.0133–0.0155;
- `rollout/raw_reward` 0.44–0.70.

Peak GPU memory (`gpu_mem_node*.csv`): 95252 MiB on node-a and 95318 MiB on node-b.

Files: `H5/run-a/` (`train.log`, `h100_config.txt`, `gpu_mem_node*.csv`, `gpu_check_node*.txt`, `ray_gpus.txt`, `nccl_env_node*.txt`, the job log). `ray_logs/` is not sent.

## Round 4 H4 SGLang self-check, `TAG=r0` (2026-11-28 21:36–21:52Z, 1 node)

**PASS:** `sglang_default.json` and `sglang_deterministic.json` both exist. The check ran on node-a with H3's rollout 0 (`runs/h3_smoke-r0/dump`), and the exclusivity check passed before the start (`extra/h4s-exclusive-check.txt`).

Reported, not gated; the B200 values are `consistency` in `reference/b200-summary.json`:

| | default | deterministic | B200 |
|---|---|---|---|
| prefill repeat, solo (bit mismatch / tokens) | 0 / 89007 | 0 / 89007 | 0 |
| prefill solo vs 16 concurrent | 0 / 89007 | 0 / 89007 | default 138 / 89781, deterministic 0 |
| greedy repeat, solo | 16 / 16 same | 16 / 16 same | 16 / 16 |
| greedy solo vs 8 concurrent (same prompts, mean token match; reported only, 16 prompts are too few to compare) | 4 / 16, 0.679 | 3 / 16, 0.550 | default 3 / 16, 0.491; deterministic 6 / 16, 0.775 |
| decode (rollout) vs prefill (solo) | 80937 / 89007 differ, mean abs 0.01435, max 1.339 | 80923 / 89007, mean abs 0.01435, max 1.339 | ne 81292, mean abs 0.0149 |

Files: `H4/sglang-r0/` holds the two JSONs, `server_default.log`, `server_det.log`, `gpu_check_node0.txt`, `gpu_mem_node0.csv` and the job log. The two `sglang_*_scores.pt` files (about 1.9 MB each) are kept on the cluster.

## Round 4 H4 trainer, `TAG=r0` (2026-11-28 20:00–21:36Z)

**PASS.** H4 ran with `h100.env` and `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`; both `nccl_env_node*.txt` contain it. Before the start, only this job was on both nodes and the job had no other step (`extra/h4t-exclusive-check.txt`). `nproc 64` on both nodes. The rollout data comes from H3's `dump/` (`runs/h3_smoke-r0/dump`).

| Part | Result |
|---|---|
| `rep_a`, `rep_b` (trainer replay of H3's 3 rollouts) | train rc 0, 3 trainer steps each, no OOM. `train_rollout_logprob_abs_diff` 0.01438 / 0.01502 / 0.01486, the same as H3 |
| `replay_bitwise.txt` (gate) | 768 / 768 files, same set; `train_log_probs` **0/2289460 differ**, `old_log_probs` **0/2289460 differ**, `advantages` and `rollout_log_probs` 0/2289460 too (B200: 0 of 2,284,383) |
| `probe_r3` (`--use-rollout-routing-replay`), not gated | cut at the 40 min limit, rc 124, no trainer step. The rollout logged `routed_experts payload is all zeros` 1238 times and retried, as on B200 |
| `probe_top` (`--true-on-policy-mode`), not gated | accepted, rc 0, 1 trainer step (`train_rollout_logprob_abs_diff` 0.01673), as on B200 |

Peak GPU memory (`gpu_mem_node*.csv`): 95201 MiB on node-a, 94837 MiB on node-b; no OOM anywhere. Files: `H4/trainer-r0/`, without the replay dumps (`rep_*/dump`, about 200 MB each) and without `ray_logs`.

## Round 4 H3 smoke, 3 steps, `TAG=r0` (2026-11-28 16:56–17:42Z)

**PASS, then stop (README round 4 step 4).** H3 ran with `h100.env` and the same `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0` as b4. Before the start, only this job was on both nodes and the job had no other step (`extra/h3-exclusive-check.txt`). `nproc 64` on both nodes.

Gates (README §H3):
- `train rc=0`.
- Three trainer lines ` - step 0: {`, ` - step 1: {`, ` - step 2: {`.
- No `nan` in `train.log`.
- First weight sync: miles ran `--check-weight-update-equal` with skip list `['mlp.gate._one']` (WeightChecker `snapshot`, then `compare`). The log has `[check_tensors] equal tensors: [...]` and no failure, and the run went on to step 2.
- `dump/rollout_data/` (`0.pt`–`2.pt`) and `dump/policy_loss_debug/` exist. They are kept on the cluster and not sent (README: no dumps).

NCCL setting: `nccl_env_node0.txt` and `nccl_env_node1.txt` both contain `NCCL_P2P_PXN_LEVEL=0`. H3 does not set `NCCL_DEBUG` (only the H2 probe does), so `train.log` has no NCCL INFO lines and no `set by environment` line to check.

Reported, not gated. The B200 values are from `reference/b200-summary.json` → `smoke_3_steps`; the mismatch fraction was not computed here (it comes from the dumps in H8).

| step | `train_rollout_logprob_abs_diff` | `train_rollout_kl` | B200 `mean_abs` / `kl_k3_mean` | `perf/rollout_time` s | `perf/train_time` s | `perf/actor_train_time` s | `perf/step_time` s |
|---|---|---|---|---|---|---|---|
| 0 | 0.01438 | 7.91e-4 | 0.01564 / 8.41e-4 | 415.8 | 247.2 | 185.1 | 992.0 |
| 1 | 0.01502 | 8.37e-4 | 0.01632 / 9.38e-4 | 384.8 | 218.0 | 167.7 | 682.5 |
| 2 | 0.01486 | 8.48e-4 | 0.01554 / 8.63e-4 | 436.9 | 216.5 | 167.3 | 682.6 |

Peak GPU memory (`gpu_mem_node*.csv`): 94598 MiB on node-a, 94804 MiB on node-b. Step times are not comparable with B200 (README: different SGLang setting and topology).

Files: `H3/smoke-r0/` holds `train.log`, `h100_config.txt`, `gpu_mem_node{0,1}.csv`, `gpu_check_node{0,1}.txt`, `ray_gpus.txt`, `nccl_env_node{0,1}.txt`, `nvidia-smi-start-node{0,1}.txt`, `stacks/` (only `node*_none.txt`, no hang), `hang_stacks_node*.log` and `h3_smoke-r0.job.log` (the job log). Not sent: `dump/` (202 MB) and `ray_logs/`.

**Stopped here, as round 4 asks:** H4–H8 are not run.

## Round 4 H2 probe b4: b3 + `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0` (2026-11-28 16:19–16:41Z)

**PASS.** train rc 0, the trainer's ` - step 0: {` line is present, no OOM, stage rc 0 (`H2/probe-b4/h2_b4_verdict.txt`).

**Deviation from the recipe:** b4 is b3's arguments (TP1, `--sglang-mem-fraction-static 0.80`) plus one NCCL environment variable, `NCCL_P2P_PXN_LEVEL=0`, passed through `NCCL_EXTRA`. No code changed, in miles, SGLang or the handoff scripts (`h_mi` at `f931a2b3e`).

Why this setting:
- The H2n probe did not reproduce the hang: `V0_h2` passed as well.
- V1 (`NCCL_RUNTIME_CONNECT=0`) was not used because its setting has no visible effect in the probe logs. There is no `set by environment` line, and its P2P connections are made at the first `all_to_all`, the same as in V0.
- V2 removes the PXN relay for P2P only. The rings keep `PXN 1 GDR 1`.

**NCCL checks**, done before reading any timing (all hold):
- `train.log`: trainer ranks on both nodes log `NCCL_P2P_PXN_LEVEL set by environment to 0`. Counted by host name in the NCCL prefix; Ray merges identical lines into "repeated Nx across cluster", so the line count is lower than the rank count.
- `nccl_env_node0.txt` and `nccl_env_node1.txt` both contain `NCCL_P2P_PXN_LEVEL=0`.
- Trainer P2P lines (`Channel xx/1 ... via NET`): 10 shown after Ray's merging, none with the relayed `NET/IB/<n>(<m>)` form. Rings: `use ring PXN 1 GDR 1`. In b3, 4 of the 8 shown P2P lines used the relayed form.

**Other checks:**
- `gpu_check_node{0,1}.txt`: `nproc 64` on both nodes.
- Only this job was on both nodes, and the job had no other step before the start (`extra/h2_b4-exclusive-check.txt`).
- No hang: `stacks/` holds only `node{0,1}_none.txt`, and `fr/` is empty, so no dump was written.

**Step 0** (from `train.log`):

| | |
|---|---|
| `perf/rollout_time` | 423.6 s |
| `perf/train_time` | 246.7 s |
| `perf/actor_train_time` | 185.5 s |
| `perf/step_time` | 932.8 s |
| `train/train_rollout_logprob_abs_diff` | 0.0144 |
| peak GPU memory (`gpu_mem_node*.csv`) | 94442 MiB on node-a, 91836 MiB on node-b |

`h100.env` was written as `SG_TP=1 SG_MEM=0.80 NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0` (`extra/h100.env`). H3 runs next with the same `NCCL_EXTRA`, then the run stops.

Files: `H2/probe-b4/` has the same set as b3 (`train.log`, `h100_config.txt`, verdict, `gpu_check`, `gpu_mem`, `nvidia-smi-start`, `stacks/`, `hang_stacks`, `ray_logs`, `ray_logs_node1`, scrape and SGLang metrics), plus `nccl_env_node{0,1}.txt` and `h2_memprobe-b4.log` (the launcher log).

## Round 4 H2n: NCCL P2P probe `r4` (2026-11-28 16:04–16:08Z)

Handoff checkout `h_mi` at `f931a2b3e`, checked against `git ls-remote` (`extra/h_mi-head-r4.txt`). In the run tree, the b3 outputs were moved to `not-green-attempts/round3/` unchanged; in this branch they stay under `H2/probe-b3/`, as committed. `run_nccl_probe.sbatch` ran with `TAG=r4` and a 50 min limit, as an overlap step in the same 2-node allocation. Before the start, `squeue -h -w` showed only this job on both nodes, and the job had no other step (`extra/h2n_nccl-r4-exclusive-check.txt`).

`verdict.txt`:

```
V0_h2 node0 rc=0 seconds=16 extra=none last=[    4.2s] V0_h2 PASS
V1_runtime_connect0 node0 rc=0 seconds=19 extra=NCCL_RUNTIME_CONNECT=0 last=[    4.3s] V1_runtime_connect0 PASS
V2_p2p_pxn0 node0 rc=0 seconds=20 extra=NCCL_P2P_PXN_LEVEL=0 last=[    3.9s] V2_p2p_pxn0 PASS
V3_cumem1 node0 rc=0 seconds=20 extra=NCCL_CUMEM_ENABLE=1 last=[    4.7s] V3_cumem1 PASS
V4_pxn_disable1 node0 rc=0 seconds=19 extra=NCCL_PXN_DISABLE=1 last=[    4.0s] V4_pxn_disable1 PASS
V0_h2 node1 rc=0 seconds=14 extra=none last=
V1_runtime_connect0 node1 rc=0 seconds=14 extra=NCCL_RUNTIME_CONNECT=0 last=
V2_p2p_pxn0 node1 rc=0 seconds=15 extra=NCCL_P2P_PXN_LEVEL=0 last=
V3_cumem1 node1 rc=0 seconds=15 extra=NCCL_CUMEM_ENABLE=1 last=
V4_pxn_disable1 node1 rc=0 seconds=14 extra=NCCL_PXN_DISABLE=1 last=
```

- Every variant passes on both nodes, with rc 0 in 14–20 s. `last=` is empty on node1 because only rank 0 prints the phases. **`V0_h2` passes too, so the probe did not reproduce the hang.** Following README step 2, the setting would then be V1 (`NCCL_RUNTIME_CONNECT=0`).
- **`set by environment` lines (NCCL 2.30.7).** V0–V4 show `NCCL_CUMEM_ENABLE` and `NCCL_NVLS_ENABLE` (×4 per node). V2 shows `NCCL_P2P_PXN_LEVEL set by environment to 0`, V3 `NCCL_CUMEM_ENABLE … to 1`, and V4 `NCCL_PXN_DISABLE … to 1` (×4 per node each). **V1 has no `NCCL_RUNTIME_CONNECT set by environment` line on either node**, and no other line that mentions it, so the V1 logs do not show that the setting was applied. The V0 and V1 logs have the same connection lines: 64 `via NET` lines after the probe's `init ok` in both.
- **b4 not started.** The README requires the chosen variable's `set by environment` line in the probe logs and in b4's `train.log`, and V1 cannot meet that with this NCCL. This is reported first; b4 waits for a decision.

Files: `H2n/h2n_nccl-r4/` (`verdict.txt`, `verdict_node{0,1}.txt`, `gpu_check_node{0,1}.txt`, `<variant>/node{0,1}.log`, the `.go` / `.done1` marker files), `H2n/h2n_nccl-r4.sbatch.log` (the sbatch script's output).

## H2 probe b3 (round 3, 2026-11-28)

Round-1 outputs were moved to `not-green-attempts/round1/` before this run. b3 is the single round-3 probe (README §H2), with `TORCH_NCCL_DUMP_ON_TIMEOUT` flight-recorder dumps and py-spy stacks taken during the hang.

**Pre-run checks (scheduler side):** `gpu_check_node{0,1}.txt`: `nproc 64` on both nodes; `extra/miles-b3-cpuset.txt` (`cpuset_check.sh`, 00:31:42Z): `nproc=64` and the same `Cpus_allowed_list` on both nodes; `nvidia-smi-start-node*.txt`: 0 MiB used on all 8 GPUs; no other job steps on the GPUs during the probe. Handoff checkout `h_mi` at `8929af9b3` during b3 (`extra/h_mi-head-b3.txt`).

**Timeline (UTC; `train.log` and `gpu_mem_*.csv` timestamps are CET = UTC+1):**
- 00:32Z start; 00:44Z rollout peak 93.5 GiB/GPU (node-a) and 90.9 GiB/GPU (node-b), from `gpu_mem_node*.csv`.
- 00:47:14Z rollout `perf 0:` (256 samples, `perf/rollout_time` 413.6 s).
- 00:47:31Z all 8 trainer ranks enter collective **seq 881**: `nccl:all_to_all`, 8 × 16 elements, the MoE token-count exchange in the first `log_probs` forward (`_token_count_exchange` token_dispatcher.py:276 ← `_dispatch`:490). Seq 880 (`_all_gather_base`) completed on all ranks. GPU memory stays ~30 GiB/GPU from here on.
- 00:57:31Z rank 0 watchdog: `WorkNCCL(SeqNum=881, OpType=ALLTOALL, NumelIn=128, NumelOut=128, Timeout(ms)=600000)`; 00:58:31Z rank 0 aborts, train rc=1.

**Where each rank was during the hang:**
- **Rank 0** finished enqueueing seq 881 (watchdog: `Last enqueued NCCL work: 881, last completed NCCL work: 880`) and waits in `_sync_token_count_exchange` (token_dispatcher.py:313), `stacks/node0_r2_pid*.txt`. Flight recorder: seq 881 `state=scheduled`.
- **Ranks 1–7** never finished enqueueing seq 881 (watchdog: `Last enqueued NCCL work: 880, last completed NCCL work: 880`). Their py-spy stacks sit in `all_to_all` ← `_token_count_exchange`:276, and their NCCL logs show the launch stuck in lazy P2P connection setup: `ncclTransportP2pSetup` → `ncclP2PPreconnectFunc` → `ncclGroupEnd`, failing with `Socket recv failed while polling for opId` / `Connection closed by remote peer` only after rank 0 aborted and closed its sockets (`ray_logs*/worker-*.out`).
- Flight recorder marks seq 881 `completed` on ranks 1–7 at 00:57:32Z, ~600 s after it started, i.e. at rank 0's abort, not because the exchange succeeded (`extra/h2_b3_fr_summary.txt`, `H2/probe-b3/fr-json/*.json.gz`).

**Reading:** a deterministic hang inside NCCL P2P connection setup for the first MoE all-to-all of the trainer, reproduced from b under clean conditions. Not an OOM (memory ~30 GiB/GPU during the hang), not CPU or GPU contention, and not the Ray `get_rollout_data` fetch (the data fetch had finished; all ranks reached the dispatch). The NCCL settings in effect (`NCCL_CUMEM_ENABLE=0`, `NCCL_NVLS_ENABLE=1`) come from the miles Ray runtime env inside the image, not from the schedule. No other settings were tried (README §H2).

**Files:** `H2/probe-b3/` holds `train.log`, `h100_config.txt`, `h2_b3_verdict.txt`, `gpu_check_node*.txt`, `nvidia-smi-start-node*.txt`, `gpu_mem_node*.csv`, `stacks/` (py-spy, two rounds per rank), `hang_stacks_node*.log`, `fr-json/` (flight recorder per rank, converted from the pickle dumps to JSON and gzipped), `ray_logs/`, `ray_logs_node1/`. All redacted with the same table as round 1.

**Gate note:** the scheduler's b3 wrapper never wrote the gate, so it still read the round-1 `FAIL b,c,d` until it was corrected by hand to `FAIL b3`. Two bugs in `u_miles_b3.sh`, both fixed: (1) `set -e` was switched back on before the verdict step, which exits 1 on FAIL, so the script stopped there (this is what happened: the schedule log has no line from the later check); (2) the next check looked for `nproc=64` while `gpu_check` writes `nproc 64`, so it would have logged `STOP: b3 gpu_check cpus not 64` even with (1) fixed. The probe itself ran to completion; only the bookkeeping was affected.

See `extra/h2_b_nccl_info_warn.txt`, multicast tracebacks, `extra/job_steps_timeline.txt`, and GPU diag in `extra/gpu_topo_nvlink_fabric.txt` when present.

## Log size notes (round 1 H2 evidence)
- `train.log` files were copied verbatim from the run tree (not head/tail truncated).
- Files over 90 MiB are stored as `*.log.gz` in this results branch.
- sacct steps <JOBID>.36–.41 (≈5 s, 2 CPU, no GPU, 2026-11-27 18:17 CET = 17:17Z): read-only overlap checks during probe b (step .35, 16:51–17:26Z); no GPU, no recipe change. Times in `extra/job_steps_timeline.txt` are CET (sacct local time).

