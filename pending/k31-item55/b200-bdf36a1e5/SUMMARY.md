# Row 55, B200 fixed-head matrix on #1008 `ae3fc5730`

Code: row 55 `bdf36a1e5` (#1008 `ae3fc5730` merged in), the same tree as H100 round 2. 8 x B200 per node,
trainer TP8 = EP8, rollout TP8, colocated; 6 rollouts (step 0 = warmup), rollout batch 8 x 8 samples,
max response 3072, seed 1234. Each job runs native, then strict, on the same nodes, with node-local JIT caches
per arm. Evidence is redacted with the H100 handoff's `collect.py` rules (`<ip>`, `<IFACE>`).

Strict / native, median of steps 1-5. Decode is SGLang's batch throughput at 16 running requests, CUDA graphs on
in both arms. Peak HBM is the per-GPU maximum over steps 1-5 (NVML, all processes). Allocator is the trainer's
CUDA allocator peak, strict minus native (GiB).

| Cell | step | rollout | train | decode tok/s (native → strict) | peak HBM GiB (native → strict) | allocator |
|---|---:|---:|---:|---|---|---:|
| 4L, 1 x 8, `score_centering` | 1.118 | 1.215 | 0.974 | 4099 → 3231 (0.79) | 44.8 → 39.2 | -1.41 |
| 4L, 1 x 8, `policy_loss` | 1.140 | 1.309 | 1.075 | 5641 → 4257 (0.75) | 44.6 → 38.9 | -1.45 |
| 4L, 2 x 8, `score_centering` | 1.040 | 1.167 | 0.919 | 3921 → 3244 (0.83) | 45.1 → 39.0 | -1.35 |
| 4L, 2 x 8, `policy_loss` | 0.969 | 1.301 | 0.791 | 5402 → 4123 (0.76) | 45.1 → 39.1 | -1.42 |
| 13L, 1 x 8, `score_centering` | 1.113 | 1.337 | 1.025 | 2575 → 1838 (0.71) | 68.5 → 62.7 | -1.45 |
| 13L, 1 x 8, `policy_loss` | 1.108 | 1.413 | 1.008 | 2697 → 1889 (0.70) | 68.8 → 62.8 | -1.44 |
| 13L, 2 x 8, `score_centering` | 1.096 | 1.290 | 1.034 | 2533 → 1827 (0.72) | 68.4 → 62.5 | -1.44 |
| 13L, 2 x 8, `policy_loss` | 1.069 | 1.402 | 0.954 | 2703 → 1901 (0.70) | 68.7 → 62.7 | -1.43 |

Host memory per node is within 3 % in every cell.

The `score_centering` cells pass the row 53 condition check (`kimi-k31.comparison-check.v1`) and carry a #994
`performance.json`. The `policy_loss` cells are conditions-only (that loss is not the recipe). #995 `create` refuses
in every cell (`Missing required CUDA evidence files`: no multi-update strict evidence); `create-probe` + `verify`
pass.

## Against the earlier B200 cells (`../l4-n1` ...)

Those ran row 55 `8be4935ac`, whose item 40 predates #1008 `64f10a981` ("every contract group bound"). Native
is unchanged (4L 1-node rollout 55.5 → 55.2 s); strict rollout is slower now because more SGLang seams are bound
(4L 1-node 52.4 → 67.0 s; strict / native decode at 16 was 0.86-1.03, now 0.70-0.83). `ae3fc5730` itself is not
the cause: the B200 dry runs give strict / native decode 0.741 at `4577efc9b` and 0.747 at `ae3fc5730`
(`../dryrun-*`).

## Against H100 round 2 (`../h100-r2`)

Decode ratio 0.70-0.83 on B200 vs 0.78-0.84 on H100; rollout 1.17-1.41 vs 1.18-1.21. HBM: strict saves
5.5-6.1 GiB per GPU on B200 in every cell (H100: 4.9-5.4 on 1 node, 1.1-1.4 on 2 nodes).
