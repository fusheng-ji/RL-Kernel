# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1274794 | 829609 | 1.51995 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129215 | 83278 | 1.01392 | 0.0115134 | 129215 | 83278 | 0 |
| 1 | 129516 | 83664 | 0.855895 | 0.0116077 | 129516 | 83664 | 0 |
| 2 | 128308 | 78574 | 0.756561 | 0.0104433 | 128308 | 78574 | 0 |
| 3 | 129112 | 84704 | 1.51742 | 0.0117377 | 129112 | 84704 | 0 |
| 4 | 127795 | 85309 | 1.06672 | 0.01178 | 127795 | 85309 | 0 |
| 5 | 125669 | 80345 | 0.527391 | 0.0104017 | 125669 | 80345 | 0 |
| 6 | 127332 | 82758 | 1.4063 | 0.0104994 | 127332 | 82758 | 0 |
| 7 | 127070 | 83133 | 1.51995 | 0.0109842 | 127070 | 83133 | 0 |
| 8 | 126978 | 83362 | 1.22487 | 0.0103188 | 126978 | 83362 | 0 |
| 9 | 123799 | 84482 | 0.619045 | 0.0105629 | 123799 | 84482 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 434 | 682 | 11.67 | 5.35 | 2.25 | 22.03 | 2,729.9 | 3,324 |
