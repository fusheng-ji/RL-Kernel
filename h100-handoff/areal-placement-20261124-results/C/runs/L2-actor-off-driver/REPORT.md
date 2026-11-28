# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 516307 | - | 1.26087 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129822 | - | 0.762061 | 0.0116841 | - | - | 0 |
| 1 | 129559 | - | 0.736349 | 0.011309 | - | - | 0 |
| 2 | 127837 | - | 1.26087 | 0.0103815 | - | - | 0 |
| 3 | 129089 | - | 0.706784 | 0.0115078 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 442 | 571 | 11.91 | 8.16 | 4.11 | 26.84 | 2,705.4 | 3,316 |
