# H3 768p (RFC #420 cuda_perf_closeout, perf5 follow-up) on 1 x 4 H100

`<RLK4>` = 895a8ed24, `<VO3>` = d87ba1393, scripts from round 1 (`h3-g6-e2e-20261202`), `site-768p.env`. One node, the four
stages one after another on the same 4 GPUs; every checkout clean (`dirty=0`) before and after each stage.

| Stage | Result | Wall time |
|---|---|---|
| F0 build + env | build exit 0; torch 2.14.0+cu130, vLLM 0.33.0, vLLM-Omni 0.33.0rc2.dev206+g6039984e3; `_C` inside `<RLK4>` | 6 min |
| F1 768p rollout (TP4) + one-GPU replay | engine exit 0, canonical exit 0; `engine.json` pass true (4 ranks agree); canonical pass true, call0/call1 video and audio bitwise (max_abs 0.0); peak 51,257 MiB on each GPU (B200 51,928) | 11 min |
| F2 P6 `ARMS="rlk omni-stock"` `SHAPES="768p g6"` | 4 rows exit 0, 4 timed requests each; median s: rlk 768p 57.38, omni-stock 768p 21.81, rlk g6 3.64, omni-stock g6 2.08; peak MiB 49,961 / 43,327 / 41,917 / 40,171 | 30 min |
| F3 the four test files of the cleanup | 461 passed, 0 skipped, 0 failed (pytest exit 0) | 19 min |
