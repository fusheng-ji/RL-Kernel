# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 516866 | - | 1.07389 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129206 | - | 0.840719 | 0.0115193 | - | - | 0 |
| 1 | 129920 | - | 0.861098 | 0.0117028 | - | - | 0 |
| 2 | 127984 | - | 1.07389 | 0.0104304 | - | - | 0 |
| 3 | 129756 | - | 0.76207 | 0.0116274 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 441 | 574 | 12.42 | 8.26 | 4.16 | 27.63 | 2,606.5 | 2,443 |
