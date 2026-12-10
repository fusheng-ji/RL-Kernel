# Row 55 (Kimi K3.1 perf cells) on H100, round 2

Code: handoff `6fc177d85` = RL-Kernel `bdf36a1e5`, the row 55 branch (#1063) with #1008 head `ae3fc5730` merged
(`84b313ca8`: fewer seam kernels per decode step). Round 1 (`../h100/`) ran #1008 `4577efc9b`; scripts, sizes,
steps and gates are the same. H100 94 GB, 4 per node; 1-node cells on one node, 2-node cells on a pair
(node-a, node-b). Each cell runs native then strict in one job, each arm with its own cold node-local caches.

Cell directories are written by the handoff's `collect.py` (`47318ffaf`: private addresses as `<ip>`, network
devices as `<IFACE>`), unchanged; every one has `probe_verified: true`. Times CET.

| Stage | Cell | Result | Wall time |
|---|---|---|---|
| C1 | `l4-n1-policy-r2` | `K31_55_CELL_PASS` | 82 min (12-09) |
| C2 | `l4-n1-sc-r2` | `K31_55_CELL_PASS` | 87 min (12-09) |
| C3 | `l4-n2-policy-r2` | `K31_55_CELL_PASS` | 61 min (12-10) |
| C4 | `l4-n2-sc-r2` | `K31_55_CELL_PASS` | 61 min (12-10) |
| C5 | `l13-n2-policy-r2` | `K31_55_CELL_PASS` | 131 min (12-10) |
| C6 | `l13-n2-sc-r2` | `K31_55_CELL_PASS` | 121 min (12-10) |

P0 was not rerun: round 1's inputs were reused (same image digest, tokenizer, dataset; the 13-layer fixture was
built for C5 / C6).

Strict / native, median of steps 1-5. Decode is SGLang's batch throughput at 16 running requests, CUDA graphs on in
both arms. Peak HBM is the per-GPU maximum over steps 1-5 (NVML, all processes).

| Cell | step | rollout | train | decode tok/s (native → strict) | peak HBM GiB (native → strict) |
|---|---:|---:|---:|---|---|
| 4L, 1 x 4, `score_centering` | 1.051 | 1.186 | 1.006 | 3319 → 2632 (0.79) | 53.0 → 47.6 |
| 4L, 1 x 4, `policy_loss` | 1.055 | 1.197 | 1.010 | 4172 → 3474 (0.83) | 52.7 → 47.8 |
| 4L, 2 x 4, `score_centering` | 1.063 * | 1.206 | 0.987 * | 3263 → 2533 (0.78) | 35.9 → 34.5 |
| 4L, 2 x 4, `policy_loss` | 0.978 * | 1.205 | 0.836 * | 4159 → 3472 (0.83) | 35.9 → 34.5 |
| 13L, 2 x 4, `score_centering` | 1.028 | 1.194 | 0.960 | 1312 → 1096 (0.84) | 81.6 → 80.5 |
| 13L, 2 x 4, `policy_loss` | 0.996 | 1.184 | 0.933 | 1329 → 1114 (0.84) | 81.6 → 80.5 |

\* Native noise. On 2 nodes the native arm's step time jumps from step to step (4L `score_centering`, steps 1-4:
125, 204, 124, 167 s), while strict stays within a few seconds (133-136 s). Rollout and decode are the stable
comparisons.

Round 1 → round 2, rollout ratio: 1.267 → 1.186 (4L 1-node `score_centering`), 1.202 → 1.197, 1.233 → 1.206,
1.205 → 1.205. The 13-layer cells have no round 1 on H100.

`report/` is `tools.validation.kimi_k31_perf_cells` over the six cells: `cells.json`, a chart per cell and
`perf-cells-ratio.png`.
