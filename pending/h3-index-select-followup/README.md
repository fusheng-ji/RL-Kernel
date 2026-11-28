# #663 follow-up: H3 selects its outputs with the PyTorch reference (cfa3ad8f3)

B200 evidence for the follow-up to RL-Align/RL-Kernel#663, one commit `cfa3ad8f3` (tree `8c1259e0`) on #663's head `9f98c250`.
The run used a commit with that same tree, archived to a node-local copy, so the benchmark JSON records no git commit;
`source_sha256` lists the measured files.

`b200/` (2 x NVIDIA B200, driver 580.126.20, the strict H3 build):

| File | What |
|---|---|
| `tests.log`, `summary.txt` | the PR's operator, registry, dispatch, validation-input and H3 packed / full-model GPU tests: 299 passed |
| `check.log` | `check_operator.py --op index_select --candidate triton`, FP32 / FP16 / BF16 at widths 32 and 96, output and input gradient: all pass, max abs error 0 |
| `example.log` | `examples/models/minimax_h3/packed_index_select.py` |
| `bench.log`, `h3.json`, `report/` | #663's `benchmark_index_select.py` at the H3 shapes (FP32, `dim=1`, 10 warmups, 100 samples), PyTorch vs Triton, and its report |
| `env.txt`, `gpus.txt`, `commits.txt` | environment (`<SRC>` = the node-local source copy), GPUs, commits |

The node was shared; backward timings are noisy (Results in the PR), the forward rows are the stable comparison.
