# H3 rollout with the staged reduce-scatter (RFC #420) on 1 x 4 H100

H1 (round 1, <CLUSTER> node-a, 03:49-03:57 CET) failed: the one-GPU replay did not match the 4-GPU rollout (call0 video max_abs 0.178); its files are kept in not-green-attempts/H1. It did not reproduce in seven later runs of the same code path (1196b3409), all equal to G1's good hashes: H1r2 in this round (<CLUSTER> node-a, node-local caches); B4 (on), B1 (off), B2 (sync) and B3 (copy) of the bisect round (<CLUSTER> node-a); B4q with the shared default caches (as H1) and B4q-local (<CLUSTER> node-a, the node where H1 failed). On <CLUSTER> node-a all 4 GPUs show 0 ECC errors and no row remaps; the Xid log was not readable. Cause unknown; treated as a one-off. Bisect results: handoff/h100-h3-staged-rs-bisect-results-20261209.

## H2 timing (recorded only; seconds per request)

Round 1, <CLUSTER> node-a (`TAG=h2srs`, 03:57-04:27 CET):

| Arm | Shape | Median s | 4 timed requests | Peak MiB |
|---|---|---|---|---|
| rlk | 768p | 48.847 | 48.656 / 49.66 / 48.671 / 49.022 | 45,721 |
| omni-stock | 768p | 21.87 | 21.879 / 21.755 / 21.861 / 22.458 | 43,327 |
| rlk | g6 | 2.956 | 2.835 / 2.96 / 2.953 / 2.959 | 41,483 |
| omni-stock | g6 | 2.104 | 2.001 / 2.088 / 2.151 / 2.121 | 40,171 |

Round 2, `<CLUSTER>` node-a (`TAG=h2srs-r2`, 18:13-18:43 CET):

| Arm | Shape | Median s | 4 timed requests | Peak MiB |
|---|---|---|---|---|
| rlk | 768p | 49.265 | 49.23 / 49.3 / 49.14 / 49.608 | 45,721 |
| omni-stock | 768p | 23.139 | 23.086 / 23.277 / 23.094 / 23.185 | 43,327 |
| rlk | g6 | 3.096 | 2.974 / 3.089 / 3.107 / 3.102 | 41,447 |
| omni-stock | g6 | 2.17 | 2.168 / 2.132 / 2.179 / 2.172 | 40,171 |

## Round 1, 2026-12-09

Handoff `582a7be92`; `<RLK6>` = `1196b3409` (new worktree, own site file), `<VO3>` = `d87ba1393`, scripts from round 1
(`h3-g6-e2e-20261202`). One node of `<JOB_7>` (node-a), right after the uneven-SP round; H0-H3 one after another on the
same 4 GPUs, each in one step holding them; every checkout clean before and after each stage. Times CET (2026-12-09).

| Stage | Result | Wall time |
|---|---|---|
| H0 build + env | build exit 0; torch 2.14.0+cu130, vLLM 0.33.0; `_C` inside `<RLK6>`; `hasattr` `h3_fp32_unit_sum_blocks` True, `deterministic_collective_reduce_scatter_reserved` True | 03:45-03:49, 4 min |
| H1 768p rollout (TP4) + one-GPU replay | **not green** (`not-green-attempts/H1/`): engine exit 0, `engine.json` pass true (4 ranks agree, repeats agree); canonical exit 0 but `pass: false`: call0 video / audio not bitwise (max_abs_video 0.1779), call1 not bitwise (0.8291). The replay's call0 digest equals the uneven-SP round's (G1); the 4-GPU rollout output changed. Peak 47,645 MiB on each GPU. Not rerun | 03:49-03:57, 8 min |
| H2 P6 `TAG=h2srs` `ARMS="rlk omni-stock"` `SHAPES="768p g6"` (recorded only) | 4 rows exit 0, 4 timed requests each. rlk 768p median 48.847 s (48.656 / 49.66 / 48.671 / 49.022); omni-stock 768p 21.87 (21.879 / 21.755 / 21.861 / 22.458); rlk g6 2.956 (2.835 / 2.96 / 2.953 / 2.959); omni-stock g6 2.104 (2.001 / 2.088 / 2.151 / 2.121); peak MiB 45,721 / 43,327 / 41,483 / 40,171 | 03:57-04:27, 30 min |
| H3 the four test files + `test_transport_deterministic_collective.py` | 505 passed, 2 skipped, 0 failed (pytest exit 0) | 04:27-04:52, 25 min |

`calls/` (tensor dumps) not included. The H1 diagnosis (D1, D2) is on its own branch.

## Round 2 (H1r2, H2r2), 2026-12-09

**Why.** H1 was not green on `<JOB_7>` node-a while its one-GPU replay matched G1. The bisect on its own branch
(B0-B4 and B4q) did not reproduce it: B0-B4 all equal G1, and B4q, the H1 configuration on the same `<JOB_7>` node-a
with the shared default caches and again with a node-local Triton cache, gave call0 / call1 = G1 both times. Round 2
reruns H1 unchanged (and H2) on another node to check that the staged reduce-scatter rollout itself is bitwise.

**Setup.** One node of `<JOB_9>` (node-a), H0 not rerun: the `<RLK6>` build of H0 (`1196b3409`, clean, `_C` inside `<RLK6>`,
both `hasattr` True, recorded again in `H1r2/H1r2-env.txt`). Triton cache node-local and new for each stage,
`VLLM_CACHE_ROOT` as in the site file (`H1r2/H1r2-cache-env.txt`). Every checkout clean before and after.

| Stage | Result | Wall time |
|---|---|---|
| H1r2 768p rollout (TP4) + one-GPU replay | **green**: engine exit 0, `engine.json` pass true; canonical exit 0, `pass: true`; call0 and call1 video / audio bitwise (max_abs_video 0.0). `calls/*` sha256 = G1 (call0 `fb32878c…`, call1 `5ad6ebcb…`), not H1. Peak 47,645 MiB on each GPU, no out-of-memory line. Engine seconds per request: A alone 24.77, B alone 16.83, A+B together 31.28 | 18:05-18:13, 8 min |
| H2r2 P6 `TAG=h2srs-r2` `ARMS="rlk omni-stock"` `SHAPES="768p g6"` (recorded only) | 4 rows exit 0, 4 timed requests each. rlk 768p median 49.265 s (49.23 / 49.3 / 49.14 / 49.608); omni-stock 768p 23.139 (23.086 / 23.277 / 23.094 / 23.185); rlk g6 3.096 (2.974 / 3.089 / 3.107 / 3.102); omni-stock g6 2.17 (2.168 / 2.132 / 2.179 / 2.172); peak MiB 45,721 / 43,327 / 41,447 / 40,171 | 18:13-18:43, 30 min |

`calls/` (tensor dumps) not included; their sha256 are in `H1r2/H1r2-calls-sha256.txt`.
