# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 40621 | 6480 | 0.398487 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 18411 | 0 | 14315 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | 0 | 0 | 0 | 4096 | 0 | 0 |
| 1 | 4096 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 4096 | 0 | 0 | 0 | 3600 | 0 | 0.121094 |
| 3 | 4062 | 0 | 0 | 0 | 0 | 0 | 1 |
| 4 | 4096 | 144 | 0.209457 | 0.000845692 | 3626 | 0 | 0.114746 |
| 5 | 4096 | 1938 | 0.398487 | 0.0119409 | 0 | 0 | 1 |
| 6 | 3867 | 107 | 0.188667 | 0.00049452 | 3425 | 0 | 0.1143 |
| 7 | 4096 | 2081 | 0.36784 | 0.0128342 | 0 | 0 | 1 |
| 8 | 4096 | 110 | 0.332451 | 0.00088594 | 3664 | 0 | 0.105469 |
| 9 | 4020 | 2100 | 0.338223 | 0.0122686 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 480 | 609 | - | 0.54 | 0.20 | 6.86 | - | 425 |
