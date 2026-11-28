# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 517590 | - | 2.47232 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129986 | - | 0.996619 | 0.0115189 | - | - | 0 |
| 1 | 129911 | - | 2.47232 | 0.0115534 | - | - | 0 |
| 2 | 129173 | - | 0.699138 | 0.0103894 | - | - | 0 |
| 3 | 128520 | - | 0.759107 | 0.01136 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 8s | 4 (1) | 443 | 574 | 12.12 | 8.22 | 4.19 | 27.25 | 2,668.0 | 2,162 |
