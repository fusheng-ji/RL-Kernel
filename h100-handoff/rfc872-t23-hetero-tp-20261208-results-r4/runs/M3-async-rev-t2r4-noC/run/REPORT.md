# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | FAIL | 10 | 40494 | 19625 | 0.493267 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 18572 | 9139 | 14476 | 7062 |

## rlkernel

- step 0: 2077 of 4096 same-version tokens mismatch
- step 2: 1431 of 3676 same-version tokens mismatch
- step 4: 2266 of 3662 same-version tokens mismatch
- step 6: 1511 of 3202 same-version tokens mismatch
- step 8: 1854 of 3936 same-version tokens mismatch

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | 2077 | 0.482822 | 0.0126778 | 4096 | 2077 | 0 |
| 1 | 4096 | 2105 | 0.490917 | 0.0124465 | 0 | 0 | 1 |
| 2 | 4096 | 1542 | 0.37365 | 0.0094504 | 3676 | 1431 | 0.102539 |
| 3 | 4090 | 1604 | 0.28093 | 0.00811173 | 0 | 0 | 1 |
| 4 | 4096 | 2396 | 0.408295 | 0.0139322 | 3662 | 2266 | 0.105957 |
| 5 | 4096 | 2028 | 0.476074 | 0.0118583 | 0 | 0 | 1 |
| 6 | 3636 | 1622 | 0.493267 | 0.0108781 | 3202 | 1511 | 0.119362 |
| 7 | 4096 | 2111 | 0.392769 | 0.0129207 | 0 | 0 | 1 |
| 8 | 4096 | 1889 | 0.25 | 0.0100869 | 3936 | 1854 | 0.0390625 |
| 9 | 4096 | 2251 | 0.371906 | 0.0127914 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 484 | 600 | - | 0.50 | 0.19 | 6.84 | - | 593 |
