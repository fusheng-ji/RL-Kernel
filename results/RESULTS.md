# RFC #954 row 19 on one H100: results

Handoff `5ff81ee80`, pin `0a526ab5d` (clean detached worktree), `run.sh <RLK> <OUT>` as written, one H100 of node-a.
torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0 toolkit for the build. Details in `launch.txt`.

| step | result | passed | skipped | failed | deselected |
|---|---|---:|---:|---:|---:|
| S0 build + env | `build rc=0`, capability `(9, 0)`, `gdn_gates_l2norm` True, `_C` under `<RLK>`, tree clean before and after | - | - | - | - |
| S1 `test_gdn_gates_l2norm.py` | green (16 passed in 6.74s) | 16 | 0 | 0 | - |
| S2 `tests/ops/linear_attn` | green (35 passed, 16 deselected in 4.17s) | 35 | 0 | 0 | 16 |

No failure, no skip, no rerun.

## `-s` report lines

```
[gates-triton-vs-spec] q max_rel=2.47e-07
[gates-triton-vs-spec] k max_rel=2.31e-07
[gates-triton-vs-spec] g max_rel=7.88e-07
[gates-triton-vs-spec] beta max_rel=7.18e-07
[gates-triton-vs-cuda] bits_equal=0.86345
[gates-l2-vs-cpu-reference] k elements_differing=0.2472 max_rel=2.30e-07
[gates-g-vs-cpu-reference] elements_differing=0.2093
[gates-l1] cuda 0.32 ms for 8192 tokens
[gates-l1] triton 0.18 ms for 8192 tokens
```

B200 reference: S1 8 s, S2 7 s; [gates-l1] CUDA 0.14 ms, Triton 0.15 ms (8192 tokens); Triton vs spec max rel q 2.5e-7, k 2.3e-7, g 7.9e-7, beta 7.2e-7; bits equal with CUDA 86.3 %.
