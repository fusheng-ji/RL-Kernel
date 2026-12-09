# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | FAIL | 3 | 6144 | 2534 | 0.49873 |

## rlkernel

- step 0: 893 mismatching tokens
- step 1: 911 mismatching tokens
- step 2: 730 mismatching tokens

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2048 | 893 | 0.279175 | 0.0107605 | 2048 | 893 | 0 |
| 1 | 2048 | 911 | 0.461735 | 0.0107456 | 2048 | 911 | 0 |
| 2 | 2048 | 730 | 0.49873 | 0.00863163 | 2048 | 730 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 19s | 3 (1) | 424 | 487 | 3.88 | 0.43 | 0.79 | 7.32 | 132.0 | 164 |
