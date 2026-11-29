# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1262068 | 796235 | 1.4835 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129253 | 83079 | 1.00314 | 0.0114744 | 129253 | 83079 | 0 |
| 1 | 130050 | 83004 | 1.03971 | 0.0113168 | 130050 | 83004 | 0 |
| 2 | 128945 | 78255 | 1.15044 | 0.0103829 | 128945 | 78255 | 0 |
| 3 | 129049 | 83968 | 0.724224 | 0.0113668 | 129049 | 83968 | 0 |
| 4 | 127252 | 83034 | 0.629305 | 0.0116574 | 127252 | 83034 | 0 |
| 5 | 122633 | 76548 | 0.580074 | 0.0104146 | 122633 | 76548 | 0 |
| 6 | 125801 | 77236 | 1.4835 | 0.0100635 | 125801 | 77236 | 0 |
| 7 | 125316 | 78235 | 0.620228 | 0.0107461 | 125316 | 78235 | 0 |
| 8 | 123101 | 76329 | 0.851543 | 0.0104316 | 123101 | 76329 | 0 |
| 9 | 120668 | 76547 | 0.710029 | 0.0103361 | 120668 | 76547 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 442 | 734 | 11.89 | 8.21 | 4.16 | 27.02 | 2,648.1 | 3,760 |
