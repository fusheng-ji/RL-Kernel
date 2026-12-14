# RFC #1015 Vidu-S3 row 40 (released offline CLI, native baseline) on H100 (2026-12-13 / 14)

Handoff `7fe3e4899`, `stage.sh` as written, `TAG=r2` for every stage (the first p0, `r1`, stopped at exit 11; see
`not-green-attempts/p0-r1/`). GPU: 4 x NVIDIA H100, driver 580.178.04. Mini set only (`WITH_PRO` not set; n3 not run).

| Stage | Where | Result |
|---|---|---|
| p0 | login node | `STAGE p0 PASS` (gated repo readable with the operator's token) |
| w0 | login node | `STAGE w0 PASS` (67 Mini files downloaded and verified, 12 min) |
| e0 | login node | `STAGE e0 PASS` (torch 2.11.0+cu130, sageattention 2.2.0, flash-attn 2.8.3.post2, python and upstream pins) |
| n0 | 4 H100, one node | `STAGE n0 PASS` (check-only Avatar / Editing; smoke x2: calls 9 / 8 / 8 = B200) |
| n1 | 4 H100, one node | `STAGE n1 PASS` (Avatar-Mini 30 s x2: calls 61 / 60 / 60 = B200) |
| n2 | 4 H100, one node | `STAGE n2 PASS` (Editing-Mini full x2: calls 181 / 181 / 181 = B200) |

Attention path on every H100 repeat: `sageattn_qk_int8_pv_fp8_cuda_sm90` (B200: `flash_attn_func`); latencies are reported in
each stage's files, not gated.

Deviations:
- `HF_TOKEN` was in the environment of the p0 / w0 / e0 process only (never in a file of the results, a log or a command line)
  and unset right after e0; n0-n2 ran without it.
- p0 was not run a second time on the GPU node (it needs the token, which was unset after w0 as instructed). Instead the n0 step
  recorded `nvidia-smi` first: 4 x H100, driver 580.178.04 (>= 580), 0 MiB used on each GPU before the start.
- `<NATIVE_DIR>/model-root` was deleted after the last stage was collected.
