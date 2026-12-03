# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1264996 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129110 | 0 | 0 | 0 | 129110 | 0 | 0 |
| 1 | 129266 | 0 | 0 | 0 | 129266 | 0 | 0 |
| 2 | 129284 | 0 | 0 | 0 | 129284 | 0 | 0 |
| 3 | 129539 | 0 | 0 | 0 | 129539 | 0 | 0 |
| 4 | 127442 | 0 | 0 | 0 | 127442 | 0 | 0 |
| 5 | 123748 | 0 | 0 | 0 | 123748 | 0 | 0 |
| 6 | 124271 | 0 | 0 | 0 | 124271 | 0 | 0 |
| 7 | 126159 | 0 | 0 | 0 | 126159 | 0 | 0 |
| 8 | 125359 | 0 | 0 | 0 | 125359 | 0 | 0 |
| 9 | 120818 | 0 | 0 | 0 | 120818 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 18s | 10 (1) | 451 | 731 | 13.99 | 6.23 | 2.56 | 25.54 | 2,255.6 | 3,563 |
