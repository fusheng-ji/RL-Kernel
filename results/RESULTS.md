# RFC #954 row 18 on one H100: results

Handoff `dacdadfe0`, pin `44fc4b5a2` (clean detached worktree), `run.sh <RLK> <OUT>` as written, one H100 of node-a.
torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0 toolkit for the build. Details in `launch.txt`.

| step | result | passed | skipped | failed | deselected |
|---|---|---:|---:|---:|---:|
| S0 build + env | `build rc=0`, capability `(9, 0)`, `causal_conv1d_packed_forward` True, `_C` under `<RLK>`, tree clean before and after | - | - | - | - |
| S1 `test_gdn_causal_conv1d_packed.py` | green (15 passed in 9.51s) | 15 | 0 | 0 | - |
| S2 `tests/ops/linear_attn` | green (35 passed, 15 deselected in 4.28s) | 35 | 0 | 0 | 15 |

No failure, no skip, no rerun.

## `-s` report lines

```
[conv-triton-vs-reference] activation=None bits_equal=1.00000
[conv-triton-vs-reference] activation=silu bits_equal=0.99999
[conv-l1] cuda 1.03 ms for 8192 tokens x 10240
[conv-l1] triton 0.60 ms for 8192 tokens x 10240
```

B200 reference: S1 8 s, S2 6 s; [conv-l1] CUDA 0.73 ms, Triton 0.43 ms (8192 tokens x 10240).
