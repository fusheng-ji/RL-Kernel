# Vidu S3 WS2 slot_sum rerun (r3) on H100: results

Handoff `handoff/h100-vs3-ws2-slotsum-20261210` at `eaad5e7e9`, `<RLK>` a full-history clone at that commit (S2a exports
`22c34df17` from it), `TAG=r3`. Collected with `scripts/collect.py` per stage (no file refused, nothing edited by hand).

| stage | verdict | start (UTC) | end (UTC) | exit codes | where |
|---|---|---|---|---|---|
| s0-r3 | PASS: build PASS, `_C` in tree True, tests PASS (89 passed) | 2026-12-10T05:17:14Z | 2026-12-10T05:22:24Z | build rc=0, pytest rc=0, focus rc=0 | node-b, GPU 0 |
| s2a-r3 | PASS: ws2 gated 11/11, gated_pass=True | 2026-12-10T05:22:25Z | 2026-12-10T05:23:05Z | ws2 rc=0 | node-b, GPUs 0-3 |
| s2-r3 | PASS: ws2 gated 24/24, gated_pass=True (reported only: strict-grad-vs-autograd/L1 skipped on 4 ranks, see run.log) | 2026-12-10T05:23:06Z | 2026-12-10T05:24:01Z | ws2 rc=0 | node-b, GPUs 0-3 |
| s3-r3 | PASS: node0 ws2 gated 46/46, gated_pass=True; node1 no JSON (global rank 0 writes it) | 2026-12-10T10:10:21Z | 2026-12-10T10:11:26Z | ws2 rc=0 on both nodes | node-a + node-b, 2 x 4 GPUs |

GPU: NVIDIA H100 (94 GB), compute capability 9.0 (each stage's `env.txt`). Driver 580.178.04: the stage outputs do not record
the driver; this is the version `nvidia-smi` reported on node-a of the same allocation the same morning (another task's
`gpu.txt`). S3's inter-node interface was pinned (`IFACE=<IFACE>`).

Copied from the results commit `610b78b9d` of `handoff/h100-vs3-ws2-slotsum-results-20261210`; environment, CUDA and node-local
cache paths are additionally masked as `<ENV>`, `<CUDA_HOME>` and `<CACHE>`. Code under test: `eaad5e7e9` = #1045 `d714a5e74` merged with
#1051 `ac35654bb` (S0, S2, S3) and #1044 `22c34df17` (S2a).
