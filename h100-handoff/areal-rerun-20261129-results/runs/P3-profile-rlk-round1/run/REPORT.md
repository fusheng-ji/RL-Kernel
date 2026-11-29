# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 4 | 516691 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129076 | 0 | 0 | 0 | 129076 | 0 | 0 |
| 1 | 129807 | 0 | 0 | 0 | 129807 | 0 | 0 |
| 2 | 129488 | 0 | 0 | 0 | 129488 | 0 | 0 |
| 3 | 128320 | 0 | 0 | 0 | 128320 | 0 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | sync | graph | FULL_DECODE_ONLY, capture 19s | 4 (1) | 457 | 625 | 13.90 | 15.28 | 6.59 | 38.62 | 2,325.4 | 1,062 |
