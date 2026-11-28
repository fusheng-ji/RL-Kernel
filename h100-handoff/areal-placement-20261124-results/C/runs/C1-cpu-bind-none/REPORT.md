# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 4 | 516589 | - | 2.95138 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129835 | - | 2.95138 | 0.0115795 | - | - | 0 |
| 1 | 130325 | - | 0.857626 | 0.0115161 | - | - | 0 |
| 2 | 128043 | - | 0.748969 | 0.0101693 | - | - | 0 |
| 3 | 128386 | - | 0.857373 | 0.0114203 | - | - | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 4 (1) | 453 | 586 | 11.89 | 8.33 | 4.18 | 27.16 | 2,713.5 | 2,536 |
