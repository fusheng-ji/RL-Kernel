# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1269944 | 499765 | 1.6566 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 128748 | 0 | 0 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128748 | 0 | 0 | 0 | 128748 | 0 | 0 |
| 1 | 129467 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 127928 | 56812 | 1.08121 | 0.0105056 | 0 | 0 | 1 |
| 3 | 128250 | 65120 | 1.07696 | 0.0121587 | 0 | 0 | 1 |
| 4 | 127134 | 65404 | 0.698383 | 0.0124878 | 0 | 0 | 1 |
| 5 | 125078 | 63780 | 1.06234 | 0.0132963 | 0 | 0 | 1 |
| 6 | 127452 | 62116 | 0.747074 | 0.0119835 | 0 | 0 | 1 |
| 7 | 126219 | 60893 | 0.713871 | 0.0121864 | 0 | 0 | 1 |
| 8 | 126514 | 62310 | 1.21708 | 0.0137357 | 0 | 0 | 1 |
| 9 | 123154 | 63330 | 1.6566 | 0.014605 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 24s | 10 (1) | 496 | 732 | - | 11.76 | 6.00 | 20.58 | - | 8,044 |
