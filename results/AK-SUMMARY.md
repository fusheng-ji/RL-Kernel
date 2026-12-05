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
