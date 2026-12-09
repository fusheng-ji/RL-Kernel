# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1272854 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129428 | 0 | 0 | 0 | 129428 | 0 | 0 |
| 1 | 129633 | 0 | 0 | 0 | 129633 | 0 | 0 |
| 2 | 129071 | 0 | 0 | 0 | 129071 | 0 | 0 |
| 3 | 129261 | 0 | 0 | 0 | 129261 | 0 | 0 |
| 4 | 126380 | 0 | 0 | 0 | 126380 | 0 | 0 |
| 5 | 124492 | 0 | 0 | 0 | 124492 | 0 | 0 |
| 6 | 127831 | 0 | 0 | 0 | 127831 | 0 | 0 |
| 7 | 127056 | 0 | 0 | 0 | 127056 | 0 | 0 |
| 8 | 126911 | 0 | 0 | 0 | 126911 | 0 | 0 |
| 9 | 122791 | 0 | 0 | 0 | 122791 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 17s | 10 (1) | 456 | 739 | 13.85 | 6.44 | 2.63 | 25.68 | 2,294.6 | 2,716 |
