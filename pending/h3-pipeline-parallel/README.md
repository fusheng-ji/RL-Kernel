# RFC #420 `ws2_pipeline_parallel` (h3-pipeline-v1): evidence

Model-layer PR (`feat/h3-pipeline-parallel`, head `d920f88d`) and the stacked training-step PR
(`feat/h3-pipeline-training-step`, head `fdbcbce6`). Paths, hosts, users and job numbers are redacted
(`<SRC>`, `<ENV>`, `<PATH>`, `<JOB>`, `<IP>`, `<PCI>`; hosts are `node-a`... `node-x`).

| Folder | What | Code |
|---|---|---|
| `b200-model/` | 50 blocks, provider boundaries, 1 node x 8 B200: every layout of the model-layer PR, the TP4 / TP8 references, the four negative controls, the GPU tests | `073b9cd7` |
| `b200-g5/` | G5 under PP, 1 node x 8 B200: 928 rows and the recipe size, schedules, export | `5e8153fb` |
| `b200-g5-control/` | G5 negative control (`--inject 30.attn.to_v.A:5`) | `008ca510` |
| `b200-2node-repro/` | 2 nodes x 4 B200: the H100 cross-node hang reproduced (TP2 x PP4, PP8), TP4 x PP2 passes; `FINDINGS.md`, the NCCL debug log | `008ca510` |
| `b200-2node-diag/` | the same, one NCCL variable per row: plain hangs, `NCCL_PXN_DISABLE=1` and `NCCL_RUNTIME_CONNECT=0` pass bitwise | `008ca510` |
| `b200-2node-fix/` | the same layouts and G5 TP2 x PP4 / PP8 with the tools setting `NCCL_RUNTIME_CONNECT=0` themselves (no variable in the job) | `fdbcbce6` |
| `h100/` | H100: P1 tests, P2 one node (strict boundaries, controls), P3 two nodes (P3-r2 the hang with NCCL debug, P3-r3 / P3-flag with `NCCL_RUNTIME_CONNECT=0` exported), P4 G5 two nodes | `008ca510` |
| `charts/` | `pp-memory.png`, `pp-g5-recipe.png` and their tables (`tables.md`) from the B200 runs | |

Each run folder has `report.json` (one entry per rank) and `run.log`; `summary.txt` lists every run of a job
(a requeued job appends its runs). Exported weight files and NCCL / flight-recorder dumps are not included.
