# RFC #954 row 20 on one H100: results

Handoff `617ed06c3`, pin `177534965` (clean detached worktree), `run.sh <RLK> <OUT>` as written, one H100 of node-a.
torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0 toolkit for the build. Details in `launch.txt`.

| step | result | passed | skipped | failed | deselected |
|---|---|---:|---:|---:|---:|
| S0 build + env | `build rc=0`, capability `(9, 0)`, `gdn_recurrence_token_serial` True, `_C` under `<RLK>`, tree clean before and after | - | - | - | - |
| S1 `test_gdn_recurrence_token_serial.py` | green (18 passed in 8.06s) | 18 | 0 | 0 | - |
| S2 `tests/ops/linear_attn` | green (35 passed, 18 deselected in 4.32s) | 35 | 0 | 0 | 18 |

No failure, no skip, no rerun.

## `-s` report lines

```
[recurrence-triton-vs-spec] out max_rel=2.02e-07 state max_rel=2.28e-07
[recurrence-triton-vs-cuda] bits_equal=0.15145
[recurrence-l1] cuda 10.3 ms for 8192 tokens, extra memory 97.5 MiB
[recurrence-l1] triton 6.1 ms for 8192 tokens, extra memory 97.5 MiB
```

B200 reference: S1 9 s, S2 7 s; [recurrence-l1] CUDA 11.3 ms, Triton 6.8 ms, extra memory 97.5 MiB (8192 tokens x 48 heads); Triton vs spec max rel output 2.0e-7, state 2.3e-7; bits equal with CUDA 15.1 %.
