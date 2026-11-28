# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 517212 | - | 1.77756 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129782 | - | 1.75592 | 0.011385 | - | - | 0 |
| 1 | 128619 | - | 0.809717 | 0.0113669 | - | - | 0 |
| 2 | 129245 | - | 0.636692 | 0.0103559 | - | - | 0 |
| 3 | 129566 | - | 1.77756 | 0.0116418 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 469 | 624 | 12.22 | 8.32 | 4.17 | 27.43 | 2,646.6 | 8,317 |
