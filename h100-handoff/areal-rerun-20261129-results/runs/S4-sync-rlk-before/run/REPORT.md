# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1265600 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129235 | 0 | 0 | 0 | 129235 | 0 | 0 |
| 1 | 129404 | 0 | 0 | 0 | 129404 | 0 | 0 |
| 2 | 128070 | 0 | 0 | 0 | 128070 | 0 | 0 |
| 3 | 128569 | 0 | 0 | 0 | 128569 | 0 | 0 |
| 4 | 127253 | 0 | 0 | 0 | 127253 | 0 | 0 |
| 5 | 125708 | 0 | 0 | 0 | 125708 | 0 | 0 |
| 6 | 125486 | 0 | 0 | 0 | 125486 | 0 | 0 |
| 7 | 126207 | 0 | 0 | 0 | 126207 | 0 | 0 |
| 8 | 125324 | 0 | 0 | 0 | 125324 | 0 | 0 |
| 9 | 120344 | 0 | 0 | 0 | 120344 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 25s | 10 (1) | 492 | 858 | 14.58 | 11.78 | 5.90 | 35.05 | 2,168.5 | 4,479 |
