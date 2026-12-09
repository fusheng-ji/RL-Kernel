# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | FAIL | 3 | 12288 | 5348 | 0.472374 |

## rlkernel

- step 0: 1779 mismatching tokens
- step 1: 1494 mismatching tokens
- step 2: 2075 mismatching tokens

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | 1779 | 0.451962 | 0.0109672 | 4096 | 1779 | 0 |
| 1 | 4096 | 1494 | 0.472374 | 0.00901114 | 4096 | 1494 | 0 |
| 2 | 4096 | 2075 | 0.398041 | 0.0121167 | 4096 | 2075 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 19s | 3 (1) | 439 | 507 | 4.79 | 1.15 | 0.52 | 8.72 | 214.0 | 232 |
