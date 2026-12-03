# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1270228 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129833 | 0 | 0 | 0 | 129833 | 0 | 0 |
| 1 | 128891 | 0 | 0 | 0 | 128891 | 0 | 0 |
| 2 | 128297 | 0 | 0 | 0 | 128297 | 0 | 0 |
| 3 | 129225 | 0 | 0 | 0 | 129225 | 0 | 0 |
| 4 | 126899 | 0 | 0 | 0 | 126899 | 0 | 0 |
| 5 | 124763 | 0 | 0 | 0 | 124763 | 0 | 0 |
| 6 | 126780 | 0 | 0 | 0 | 126780 | 0 | 0 |
| 7 | 127316 | 0 | 0 | 0 | 127316 | 0 | 0 |
| 8 | 126489 | 0 | 0 | 0 | 126489 | 0 | 0 |
| 9 | 121735 | 0 | 0 | 0 | 121735 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 452 | 740 | 14.00 | 6.87 | 2.84 | 26.47 | 2,263.3 | 4,172 |
