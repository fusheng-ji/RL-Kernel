# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1280180 | 300013 | 1.46534 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 524298 | 0 | 196531 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128851 | 0 | 0 | 0 | 128851 | 0 | 0 |
| 1 | 129985 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 128904 | 10169 | 0.709152 | 0.00192537 | 102563 | 0 | 0.204346 |
| 3 | 129324 | 64668 | 0.874126 | 0.0120457 | 0 | 0 | 1 |
| 4 | 126582 | 11375 | 0.49662 | 0.00233962 | 100264 | 0 | 0.207913 |
| 5 | 126751 | 62197 | 0.93399 | 0.0126464 | 0 | 0 | 1 |
| 6 | 128445 | 12662 | 0.744125 | 0.00241492 | 97120 | 0 | 0.243879 |
| 7 | 127972 | 63028 | 1.46246 | 0.0125602 | 0 | 0 | 1 |
| 8 | 127672 | 13977 | 0.868977 | 0.00302711 | 95500 | 0 | 0.251989 |
| 9 | 125694 | 61937 | 1.46534 | 0.0138424 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 458 | 701 | - | 6.93 | 2.95 | 21.07 | - | 6,592 |
