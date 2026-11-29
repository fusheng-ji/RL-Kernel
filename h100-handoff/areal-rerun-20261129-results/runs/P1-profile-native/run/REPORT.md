# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 514240 | - | 0.868293 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129541 | - | 0.868293 | 0.0113365 | - | - | 0 |
| 1 | 129265 | - | 0.73049 | 0.011404 | - | - | 0 |
| 2 | 127961 | - | 0.665844 | 0.0103662 | - | - | 0 |
| 3 | 127473 | - | 0.719835 | 0.0113825 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 436 | 811 | 11.73 | 62.40 | 26.43 | 103.37 | 2,736.7 | 5,108 |
