# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1279466 | 806533 | 1.12147 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| native | 482419 | 304930 | 111268 | 72757 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129383 | 83660 | 0.600978 | 0.0116703 | 129383 | 83660 | 0 |
| 1 | 129062 | 83024 | 0.795744 | 0.0115693 | 0 | 0 | 1 |
| 2 | 128769 | 77726 | 1.12147 | 0.0104636 | 93624 | 56772 | 0.272931 |
| 3 | 129167 | 84379 | 0.800127 | 0.011871 | 0 | 0 | 1 |
| 4 | 127546 | 83471 | 0.779177 | 0.0118261 | 85932 | 57226 | 0.326267 |
| 5 | 126533 | 78439 | 1.02209 | 0.0114078 | 0 | 0 | 1 |
| 6 | 128668 | 80073 | 1.03584 | 0.0110293 | 86846 | 54823 | 0.325038 |
| 7 | 127979 | 79861 | 0.758154 | 0.0117737 | 0 | 0 | 1 |
| 8 | 127193 | 76774 | 0.801118 | 0.0109842 | 86634 | 52449 | 0.318878 |
| 9 | 125166 | 79126 | 0.85963 | 0.0128689 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | async | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 432 | 634 | - | 5.38 | 2.38 | 16.52 | - | 6,570 |
