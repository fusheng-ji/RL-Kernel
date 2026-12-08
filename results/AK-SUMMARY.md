# INK-56 attention kernel on H100 (handoff `659b4842f`, code `ffc840b29`), TAG r1

Run 2026-12-04/05 on node-a / node-b of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image (`miles-inkling2-mini.sqsh`, H0 digest `sha256:0a106222...`), one Miles-image step per node holding its 4 GPUs (no `--overlap`), each stage pinned to one GPU of that step, nothing else on that GPU. Card 0 of node-a, 12-05 03:37-03:47 CET (AK0 -> AK1 -> AK3 -> AK2 -> AK4, one after the other; AK2 / AK4 on
a card with nothing else on it). Started with `run_in_step.sh` (pinned `CUDA_VISIBLE_DEVICES=0`), so each stage's job
log is its run directory's `stage.log`. (The attn README asks for `SUMMARY.md`; that name is taken by the strict-model
summary on this shared branch, so this one is `AK-SUMMARY.md`.)

| Stage | Verdict | |
|---|---|---|
| AK0 | PASS | 6 gate lines, 0 FAIL |
| AK1 | PASS | 49 gate lines, 0 FAIL |
| AK2 | PASS | 19 gate lines, 0 FAIL |
| AK3 | PASS | 8 gate lines, 0 FAIL |
| AK4 | PASS | 2 gate lines, 0 FAIL |

GPU (`AK0/gpu.txt`): == CUDA_VISIBLE_DEVICES=0, GPUs seen by torch: 1 == gpu NVIDIA H100, 9.0, 95830 MiB, 4 MiB, 580.178.04

AK2 timings and AK4 candidates: `AK2/bench.json` / `bench.log`, `AK4/config_sweep.json` / `config_sweep.log` (B200 values in
the handoff's `reference/`).

## Round 2 (handoff `7ad1c8a03`, SM90 backward launch config), TAG r2

Run 2026-12-08 12:42–12:52 CET on node-a card 0, inside the Miles image (same image as r1), one Miles-image step holding the node's 4 GPUs (no `--overlap`), stages pinned to `CUDA_VISIBLE_DEVICES=0` with `run_in_step.sh` one after the other (AK0 -> AK1 -> AK3 -> AK2 -> AK4), nothing else on that card. Job log of each stage: its run directory's `stage.log` (`job.log`). Collected with the handoff's `collect.sh` into `results/AK<n>-r2/` (scan clean), round 1 unchanged.

| Stage | Verdict | |
|---|---|---|
| AK0-r2 | PASS | 6 gates, 0 FAIL (torch 2.14.1+cu130, Triton 3.8.0, CC 9.0, code blobs = reference, repo clean) |
| AK1-r2 | PASS | 48 passed, 1 warning, nothing failed / skipped |
| AK2-r2 | PASS | 19 gates, 0 FAIL |
| AK3-r2 | PASS | 8 gates, 0 FAIL (digests byte-identical run 1 = run 2 = run 3 fresh cache) |
| AK4-r2 | PASS | 52 candidates; fwd max abs vs default 4.0e-3; bwd max grad rel_l2 0.0 |

GPU (`AK0-r2/gpu.txt`): NVIDIA H100, 9.0, 95830 MiB (94 GB), driver 580.178.04.

AK2 (ms; B200 = handoff `reference/b200-current-miles-image/b200-AK2-bench.json`):

| case | ours fwd r2 / r1 / B200 | ours fwd+bwd r2 / r1 / B200 |
|---|---|---|
| local 6144 | 1.331 / 1.321 / 0.652 | 3.473 / 3.967 / 2.313 |
| full 6144 | 2.425 / 2.403 / 1.133 | 5.442 / 6.285 / 4.166 |
| local 6144+4096+2048+1024 | 2.131 / 2.115 / 1.087 | 5.793 / 6.883 / 4.071 |
| full 6144+4096+2048+1024 | 4.250 / 4.161 / 1.841 | 9.261 / 10.474 / 6.803 |
| decode local B32x6144 (packed) | 0.540 / 0.524 / 0.294 | – |
| decode full B32x6144 (packed) | 0.875 / 0.870 / 0.463 | – |

The new SM90 backward config cuts fwd+bwd by 12–16 % against r1; forward unchanged (within about 2 %).

AK4 (sum of ms over the sweep cases per kernel and layer type; default = fwd (4, 2), dq (4, 2), dk/dv (4, 2)):

| kernel | layer | fastest | default | r1 config |
|---|---|---|---|---|
| fwd | local | (4, 2) 2.458 | 2.458 | – |
| fwd | full | (8, 2) 5.583 | 5.821 | – |
| dq | local | (4, 2) 2.776 | 2.776 | (8, 3) 3.437 |
| dq | full | (4, 2) 3.319 | 3.319 | (8, 3) 5.190 |
| dk/dv | local | (4, 2) 2.210 | 2.210 | (4, 1) 3.216 |
| dk/dv | full | (4, 2) 4.214 | 4.214 | (4, 1) 4.426 |

All 32 backward candidate rows give gradients bitwise equal to the new default (`grad_bitwise_vs_default` true), including the r1 configs dq (8, 3) and dk/dv (4, 1): the new default did not change the SM90 gradient bits. Deviations: none (no rerun, no resource change).
