# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | FAIL | 3 | 388280 | 184193 | 0.736721 |

## rlkernel

- step 0: 63450 mismatching tokens
- step 1: 63269 mismatching tokens
- step 2: 57474 mismatching tokens

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129873 | 63450 | 0.709148 | 0.0117345 | 129873 | 63450 | 0 |
| 1 | 129880 | 63269 | 0.736721 | 0.0118329 | 129880 | 63269 | 0 |
| 2 | 128527 | 57474 | 0.648796 | 0.0104849 | 128527 | 57474 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 68s | 3 (1) | 518 | 623 | 13.05 | 7.21 | 2.95 | 26.12 | 2,474.7 | 1,673 |
