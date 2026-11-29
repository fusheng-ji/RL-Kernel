# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1260212 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129850 | 0 | 0 | 0 | 129850 | 0 | 0 |
| 1 | 129075 | 0 | 0 | 0 | 129075 | 0 | 0 |
| 2 | 128534 | 0 | 0 | 0 | 128534 | 0 | 0 |
| 3 | 129041 | 0 | 0 | 0 | 129041 | 0 | 0 |
| 4 | 126807 | 0 | 0 | 0 | 126807 | 0 | 0 |
| 5 | 122400 | 0 | 0 | 0 | 122400 | 0 | 0 |
| 6 | 126335 | 0 | 0 | 0 | 126335 | 0 | 0 |
| 7 | 126353 | 0 | 0 | 0 | 126353 | 0 | 0 |
| 8 | 122525 | 0 | 0 | 0 | 122525 | 0 | 0 |
| 9 | 119292 | 0 | 0 | 0 | 119292 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 480 | 764 | 13.68 | 6.85 | 2.83 | 26.16 | 2,297.3 | 4,150 |
