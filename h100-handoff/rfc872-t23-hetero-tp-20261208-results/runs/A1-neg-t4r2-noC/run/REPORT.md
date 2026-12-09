# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | FAIL | 3 | 387130 | 181075 | 0.907013 |

## rlkernel

- step 0: 62486 mismatching tokens
- step 1: 60846 mismatching tokens
- step 2: 57743 mismatching tokens

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129306 | 62486 | 0.67614 | 0.0114669 | 129306 | 62486 | 0 |
| 1 | 128437 | 60846 | 0.661213 | 0.0111733 | 128437 | 60846 | 0 |
| 2 | 129387 | 57743 | 0.907013 | 0.0104134 | 129387 | 57743 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 38s | 3 (1) | 472 | 571 | 11.68 | 7.13 | 2.90 | 24.47 | 2,759.5 | 3,027 |
