# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1273376 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129219 | 0 | 0 | 0 | 129219 | 0 | 0 |
| 1 | 129097 | 0 | 0 | 0 | 129097 | 0 | 0 |
| 2 | 129644 | 0 | 0 | 0 | 129644 | 0 | 0 |
| 3 | 130061 | 0 | 0 | 0 | 130061 | 0 | 0 |
| 4 | 126208 | 0 | 0 | 0 | 126208 | 0 | 0 |
| 5 | 126043 | 0 | 0 | 0 | 126043 | 0 | 0 |
| 6 | 126312 | 0 | 0 | 0 | 126312 | 0 | 0 |
| 7 | 127258 | 0 | 0 | 0 | 127258 | 0 | 0 |
| 8 | 126254 | 0 | 0 | 0 | 126254 | 0 | 0 |
| 9 | 123280 | 0 | 0 | 0 | 123280 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 18s | 10 (1) | 449 | 728 | 13.86 | 6.20 | 2.57 | 25.40 | 2,293.6 | 3,985 |
