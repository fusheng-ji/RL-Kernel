# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1267872 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129960 | 0 | 0 | 0 | 129960 | 0 | 0 |
| 1 | 129207 | 0 | 0 | 0 | 129207 | 0 | 0 |
| 2 | 128759 | 0 | 0 | 0 | 128759 | 0 | 0 |
| 3 | 129557 | 0 | 0 | 0 | 129557 | 0 | 0 |
| 4 | 127351 | 0 | 0 | 0 | 127351 | 0 | 0 |
| 5 | 124652 | 0 | 0 | 0 | 124652 | 0 | 0 |
| 6 | 125495 | 0 | 0 | 0 | 125495 | 0 | 0 |
| 7 | 125863 | 0 | 0 | 0 | 125863 | 0 | 0 |
| 8 | 124940 | 0 | 0 | 0 | 124940 | 0 | 0 |
| 9 | 122088 | 0 | 0 | 0 | 122088 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 18s | 10 (1) | 583 | 893 | 13.51 | 6.46 | 2.63 | 25.37 | 2,346.0 | 4,405 |
