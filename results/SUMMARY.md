# H3 rollout with the staged reduce-scatter (RFC #420) on 1 x 4 H100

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
