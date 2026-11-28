# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 517637 | - | 0.929441 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129700 | - | 0.768754 | 0.0116032 | - | - | 0 |
| 1 | 130110 | - | 0.929441 | 0.0114774 | - | - | 0 |
| 2 | 128587 | - | 0.786312 | 0.0106525 | - | - | 0 |
| 3 | 129240 | - | 0.742819 | 0.0114818 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 447 | 578 | 12.03 | 8.24 | 4.18 | 27.19 | 2,690.3 | 1,265 |
