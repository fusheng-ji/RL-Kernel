# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1265340 | 787694 | 1.43017 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129885 | 83790 | 0.67934 | 0.0116139 | 129885 | 83790 | 0 |
| 1 | 129271 | 83677 | 1.13331 | 0.0116269 | 129271 | 83677 | 0 |
| 2 | 129163 | 78741 | 1.34336 | 0.0104519 | 129163 | 78741 | 0 |
| 3 | 128546 | 82851 | 0.786451 | 0.0113809 | 128546 | 82851 | 0 |
| 4 | 127860 | 83676 | 0.757021 | 0.011851 | 127860 | 83676 | 0 |
| 5 | 124243 | 75873 | 0.828761 | 0.0103711 | 124243 | 75873 | 0 |
| 6 | 125469 | 75852 | 1.43017 | 0.0103438 | 125469 | 75852 | 0 |
| 7 | 125413 | 76589 | 0.874512 | 0.0109032 | 125413 | 76589 | 0 |
| 8 | 125000 | 73616 | 0.708444 | 0.00996304 | 125000 | 73616 | 0 |
| 9 | 120490 | 73029 | 0.755457 | 0.0104958 | 120490 | 73029 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 439 | 732 | 11.76 | 8.24 | 4.20 | 26.99 | 2,681.6 | 4,481 |
