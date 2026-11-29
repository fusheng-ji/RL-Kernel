# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1280473 | 320633 | 0.965668 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 528199 | 0 | 236094 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128942 | 0 | 0 | 0 | 128942 | 0 | 0 |
| 1 | 130133 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 128428 | 10755 | 0.724403 | 0.00197966 | 101318 | 0 | 0.211091 |
| 3 | 129640 | 67317 | 0.737328 | 0.012401 | 0 | 0 | 1 |
| 4 | 127171 | 15401 | 0.724648 | 0.00288559 | 93000 | 0 | 0.268701 |
| 5 | 126133 | 65377 | 0.965668 | 0.0124822 | 0 | 0 | 1 |
| 6 | 129376 | 8536 | 0.624523 | 0.00148183 | 109753 | 0 | 0.151674 |
| 7 | 127039 | 65247 | 0.619846 | 0.0119881 | 0 | 0 | 1 |
| 8 | 128124 | 16844 | 0.707317 | 0.00322672 | 95186 | 0 | 0.257079 |
| 9 | 125487 | 71156 | 0.877419 | 0.0133155 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 456 | 696 | - | 6.91 | 2.97 | 20.90 | - | 5,464 |
