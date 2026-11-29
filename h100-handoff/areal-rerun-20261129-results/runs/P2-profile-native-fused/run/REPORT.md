# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 516723 | - | 1.08113 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129593 | - | 0.895393 | 0.0116134 | - | - | 0 |
| 1 | 129515 | - | 0.783909 | 0.0113276 | - | - | 0 |
| 2 | 128121 | - | 0.606422 | 0.0106354 | - | - | 0 |
| 3 | 129494 | - | 1.08113 | 0.0113471 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 433 | 592 | 11.78 | 14.82 | 6.07 | 35.48 | 2,738.6 | 6,608 |
