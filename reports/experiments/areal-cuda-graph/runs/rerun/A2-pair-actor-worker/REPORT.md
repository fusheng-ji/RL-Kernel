# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 517613 | - | 1.01477 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129545 | - | 0.86596 | 0.0115197 | - | - | 0 |
| 1 | 130400 | - | 0.720462 | 0.011188 | - | - | 0 |
| 2 | 128506 | - | 1.01477 | 0.0105876 | - | - | 0 |
| 3 | 129162 | - | 0.859323 | 0.0116646 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 462 | 609 | 11.97 | 8.17 | 4.13 | 26.99 | 2,703.3 | 6,476 |
