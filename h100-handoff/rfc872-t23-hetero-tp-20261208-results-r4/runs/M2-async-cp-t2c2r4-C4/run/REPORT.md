# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 40075 | 4656 | 0.658115 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 16852 | 0 | 12756 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | 0 | 0 | 0 | 4096 | 0 | 0 |
| 1 | 4096 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 4096 | 0 | 0 | 0 | 3270 | 0 | 0.20166 |
| 3 | 4096 | 0 | 0 | 0 | 0 | 0 | 1 |
| 4 | 4096 | 0 | 0 | 0 | 3418 | 0 | 0.165527 |
| 5 | 4036 | 0 | 0 | 0 | 0 | 0 | 1 |
| 6 | 3438 | 261 | 0.476128 | 0.00189461 | 2590 | 0 | 0.246655 |
| 7 | 4096 | 2087 | 0.658115 | 0.0138681 | 0 | 0 | 1 |
| 8 | 4096 | 159 | 0.445805 | 0.00109741 | 3478 | 0 | 0.150879 |
| 9 | 3929 | 2149 | 0.370674 | 0.0116637 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 20s | 10 (1) | 450 | 568 | - | 1.02 | 0.39 | 7.29 | - | 335 |
