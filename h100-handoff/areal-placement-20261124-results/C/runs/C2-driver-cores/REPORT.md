# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 517221 | - | 3.55162 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129399 | - | 0.808443 | 0.0112432 | - | - | 0 |
| 1 | 129771 | - | 0.599226 | 0.0112281 | - | - | 0 |
| 2 | 129104 | - | 0.800788 | 0.0101946 | - | - | 0 |
| 3 | 128947 | - | 3.55162 | 0.0115063 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 439 | 582 | 11.88 | 8.39 | 4.30 | 27.34 | 2,722.6 | 3,574 |
