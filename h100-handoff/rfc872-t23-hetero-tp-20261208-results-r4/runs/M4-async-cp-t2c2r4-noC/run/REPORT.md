# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | FAIL | 10 | 40592 | 19664 | 0.526981 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 15082 | 7925 | 10986 | 5823 |

## rlkernel

- step 0: 2102 of 4096 same-version tokens mismatch
- step 2: 643 of 1236 same-version tokens mismatch
- step 3: 958 of 2016 same-version tokens mismatch
- step 4: 852 of 1216 same-version tokens mismatch
- step 5: 1261 of 2048 same-version tokens mismatch
- step 6: 406 of 864 same-version tokens mismatch
- step 8: 1703 of 3606 same-version tokens mismatch

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4096 | 2102 | 0.257217 | 0.011982 | 4096 | 2102 | 0 |
| 1 | 4096 | 2054 | 0.490917 | 0.0123865 | 0 | 0 | 1 |
| 2 | 4096 | 1614 | 0.452057 | 0.00911862 | 1236 | 643 | 0.698242 |
| 3 | 4096 | 1646 | 0.303902 | 0.00928688 | 2016 | 958 | 0.507812 |
| 4 | 4096 | 2382 | 0.388153 | 0.013866 | 1216 | 852 | 0.703125 |
| 5 | 4096 | 2119 | 0.408142 | 0.0130254 | 2048 | 1261 | 0.5 |
| 6 | 3728 | 1513 | 0.48708 | 0.00956077 | 864 | 406 | 0.76824 |
| 7 | 4096 | 2140 | 0.461758 | 0.0128203 | 0 | 0 | 1 |
| 8 | 4096 | 1825 | 0.526981 | 0.0102093 | 3606 | 1703 | 0.119629 |
| 9 | 4096 | 2269 | 0.390575 | 0.0132163 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 459 | 581 | - | 1.65 | 0.35 | 7.60 | - | 468 |
