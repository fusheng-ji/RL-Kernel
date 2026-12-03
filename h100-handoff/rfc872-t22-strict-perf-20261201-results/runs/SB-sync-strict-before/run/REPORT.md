# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1265758 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128748 | 0 | 0 | 0 | 128748 | 0 | 0 |
| 1 | 128752 | 0 | 0 | 0 | 128752 | 0 | 0 |
| 2 | 129168 | 0 | 0 | 0 | 129168 | 0 | 0 |
| 3 | 128990 | 0 | 0 | 0 | 128990 | 0 | 0 |
| 4 | 127257 | 0 | 0 | 0 | 127257 | 0 | 0 |
| 5 | 123038 | 0 | 0 | 0 | 123038 | 0 | 0 |
| 6 | 126244 | 0 | 0 | 0 | 126244 | 0 | 0 |
| 7 | 127418 | 0 | 0 | 0 | 127418 | 0 | 0 |
| 8 | 124816 | 0 | 0 | 0 | 124816 | 0 | 0 |
| 9 | 121327 | 0 | 0 | 0 | 121327 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 580 | 900 | 13.60 | 6.95 | 2.83 | 26.14 | 2,328.8 | 5,373 |
