# RFC #954 row 21 (CUDA + Triton backward) on one H100: results

Handoff `d08de9259`, pin `1f457ad42` (clean detached worktree), `run.sh <RLK> <OUT>` as written, one H100 of node-a.
torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0 toolkit for the build. Details in `launch.txt`.

This is the second try. The first one (same handoff, pin, `run.sh`) was killed during the build by our step memory
limit (64 GB, `OUT_OF_MEMORY`, peak about 60.5 GiB): no code problem, its S1 / S2 numbers do not count (no `_C`).
It is kept in `not-green-attempts/attempt1-step-oom/`. The rerun changed only the step memory limit (256 GB).

| step | result | passed | skipped | failed | deselected |
|---|---|---:|---:|---:|---:|
| S0 build + env | `build rc=0`, capability `(9, 0)`, all 7 `_C` functions True, `_C` under `<RLK>`, tree clean before and after | - | - | - | - |
| S1 backward (CUDA conv/gates, CUDA recurrence, Triton) | green (30 passed in 20.69s) | 30 | 0 | 0 | - |
| S2 rows 18-20 forward + state contract | green (84 passed, 30 deselected in 13.27s) | 84 | 0 | 0 | 30 |

No failure, no skip, no `-x -s` rerun.

## `-s` report lines: S1

```
[conv-bwd-vs-fp64] torch.float32 dx=3.73e-07 dw=4.35e-07 db=4.08e-07 dstate=3.35e-07
[conv-bwd-vs-fp64] torch.bfloat16 dx=4.01e-03 dw=2.81e-03 db=2.51e-03 dstate=3.22e-03
[conv-bwd-split-dw] max_rel(dw1+dw2 vs dw)=3.82e-07
[gates-bwd-vs-fp64] torch.float32 norm=True dqk=1.06e-07 da=1.03e-07 db=2.24e-07 dA_log=2.04e-07 ddt_bias=1.41e-07
[gates-bwd-vs-fp64] torch.bfloat16 norm=True dqk=1.85e-03 da=1.85e-03 db=2.38e-03 dA_log=1.22e-07 ddt_bias=1.18e-07
[gates-bwd-vs-fp64] torch.float32 norm=False dqk=3.95e-09 da=1.03e-07 db=2.24e-07 dA_log=2.04e-07 ddt_bias=1.41e-07
[gates-bwd-vs-fp64] torch.bfloat16 norm=False dqk=3.07e-03 da=1.85e-03 db=2.38e-03 dA_log=1.22e-07 ddt_bias=1.18e-07
[rec-bwd-vs-fp64] torch.float32 dq=2.81e-07 dk=2.74e-07 dv=3.74e-07 dg=2.48e-07 dbeta=3.00e-07 dstate=1.41e-07
[rec-bwd-vs-fp64] torch.bfloat16 dq=2.49e-03 dk=4.91e-04 dv=3.74e-07 dg=1.69e-03 dbeta=2.95e-04 dstate=2.80e-03
[rec-bwd-l1] 217 ms for 8192 tokens x 48 heads, extra memory 774 MiB
[triton-conv-bwd-vs-fp64] torch.float32 dx=3.73e-07 dw=4.64e-07 db=4.08e-07 dstate=3.35e-07
[triton-conv-bwd-vs-fp64] torch.bfloat16 dx=4.01e-03 dw=2.81e-03 db=2.51e-03 dstate=3.22e-03
[triton-gates-bwd-vs-fp64] torch.float32 norm=True dqk=9.31e-08 da=1.03e-07 db=2.24e-07 dA_log=2.04e-07 ddt_bias=1.41e-07
[triton-gates-bwd-vs-fp64] torch.bfloat16 norm=True dqk=1.85e-03 da=1.85e-03 db=2.38e-03 dA_log=2.63e-07 ddt_bias=1.18e-07
[triton-gates-bwd-vs-fp64] torch.float32 norm=False dqk=3.95e-09 da=1.03e-07 db=2.24e-07 dA_log=2.04e-07 ddt_bias=1.41e-07
[triton-gates-bwd-vs-fp64] torch.bfloat16 norm=False dqk=3.07e-03 da=1.85e-03 db=2.38e-03 dA_log=2.63e-07 ddt_bias=1.18e-07
[triton-rec-bwd-vs-fp64] torch.float32 dq=1.74e-07 dk=1.47e-07 dv=1.33e-07 dg=1.39e-07 dbeta=1.33e-07 dstate=1.68e-07
[triton-rec-bwd-vs-fp64] torch.bfloat16 dq=2.49e-03 dk=4.91e-04 dv=1.38e-07 dg=1.68e-03 dbeta=2.95e-04 dstate=2.80e-03
[triton-rec-bwd-interval] torch.float32 dq@1=0.00e+00 dk@1=0.00e+00 dv@1=0.00e+00 dg@1=0.00e+00 dbeta@1=0.00e+00 dstate@1=0.00e+00 dq@7=0.00e+00 dk@7=0.00e+00 dv@7=0.00e+00 dg@7=0.00e+00 dbeta@7=0.00e+00 dstate@7=0.00e+00 dq@64=0.00e+00 dk@64=0.00e+00 dv@64=0.00e+00 dg@64=0.00e+00 dbeta@64=0.00e+00 dstate@64=0.00e+00
[triton-rec-bwd-interval] torch.bfloat16 dq@1=0.00e+00 dk@1=0.00e+00 dv@1=0.00e+00 dg@1=0.00e+00 dbeta@1=0.00e+00 dstate@1=0.00e+00 dq@7=0.00e+00 dk@7=0.00e+00 dv@7=0.00e+00 dg@7=0.00e+00 dbeta@7=0.00e+00 dstate@7=0.00e+00 dq@64=0.00e+00 dk@64=0.00e+00 dv@64=0.00e+00 dg@64=0.00e+00 dbeta@64=0.00e+00 dstate@64=0.00e+00
[triton-rec-bwd-l1] 52 ms for 8192 tokens x 48 heads, extra memory 3787 MiB
```

## `-s` report lines: S2

```
[conv-triton-vs-reference] activation=None bits_equal=1.00000
[conv-triton-vs-reference] activation=silu bits_equal=0.99999
[conv-l1] cuda 0.98 ms for 8192 tokens x 10240
[conv-l1] triton 0.60 ms for 8192 tokens x 10240
[gates-triton-vs-spec] q max_rel=2.47e-07
[gates-triton-vs-spec] k max_rel=2.31e-07
[gates-triton-vs-spec] g max_rel=7.88e-07
[gates-triton-vs-spec] beta max_rel=7.18e-07
[gates-triton-vs-cuda] bits_equal=0.86345
[gates-l2-vs-cpu-reference] k elements_differing=0.2472 max_rel=2.30e-07
[gates-g-vs-cpu-reference] elements_differing=0.2093
[softplus-form] x=-20 log1p(exp)=2.061153e-09 log(1+exp)=0.000000e+00
[gates-l1] cuda 0.13 ms for 8192 tokens
[gates-l1] triton 0.18 ms for 8192 tokens
[recurrence-triton-vs-spec] out max_rel=2.02e-07 state max_rel=2.28e-07
[recurrence-triton-vs-cuda] bits_equal=0.15145
[recurrence-l1] cuda 9.9 ms for 8192 tokens, extra memory 97.5 MiB
[recurrence-l1] triton 6.2 ms for 8192 tokens, extra memory 97.5 MiB
```

B200 reference: S1 7 s, S2 11 s; FP64 autograd relative errors conv 3.7e-7 to 4.6e-7, gates about 1e-7 to 2e-7,
recurrence FP32 1.1e-7 to 2.2e-7; Triton vs CUDA FP32 1e-7 to 4e-7, BF16 at most 1e-3; L1 backward (8192 tokens x 48 heads)
CUDA 203 ms / 774 MiB, Triton 47 ms / 3.8 GiB. H100: S1 20.7 s, S2 13.3 s; CUDA 217 ms / 774 MiB, Triton 52 ms / 3787 MiB.
