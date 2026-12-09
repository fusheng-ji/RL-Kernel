# H3 uneven sequence parallelism (RFC #420 cuda_perf_closeout) on 1 x 4 H100

Handoff `613fadaf8`; `<RLK5>` = `7f2969e80` (its parent), `<VO3>` = `d87ba1393`, scripts from round 1 (`h3-g6-e2e-20261202`),
site file as the 768p round with `RLK_W` and the caches changed. One node of `<JOB_7>` (node-a), the four stages one after
another on the same 4 GPUs, each in one step holding them; every checkout clean (`dirty=0`) before and after each stage.
Times CET (2026-12-09).

| Stage | Result | Wall time |
|---|---|---|
| G0 build + env | build exit 0; torch 2.14.0+cu130, vLLM 0.33.0; `_C` inside `<RLK5>` | 02:57-03:01, 4 min |
| G1 768p rollout (TP4) + one-GPU replay | engine exit 0, canonical exit 0; `engine.json` pass true (4 ranks agree); canonical pass true, call0 / call1 video and audio bitwise (max_abs 0.0); peak 48,677 MiB on each GPU (768p round 51,257) | 03:01-03:12, 11 min |
| G2 P6 `TAG=g2usp` `ARMS="rlk omni-stock"` `SHAPES="768p g6"` | 4 rows exit 0, 4 timed requests each. rlk 768p median 50.796 s (50.003 / 51.15 / 51.14 / 50.453); omni-stock 768p 21.765 (21.667 / 21.754 / 22.558 / 21.776); rlk g6 3.215 (2.987 / 3.202 / 3.232 / 3.227); omni-stock g6 2.102 (2.047 / 2.084 / 2.119 / 2.166); peak MiB 46,495 / 43,327 / 41,507 / 40,171 | 03:12-03:42, 30 min |
| G3 uneven-SP tests (`-k uneven`, three files) | 38 passed, 331 deselected, 0 failed (pytest exit 0) | 03:42-03:45, 3 min |

No not-green attempts. `G1/calls/` (tensor dumps) not included, as the README says.
