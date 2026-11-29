# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1279412 | 807650 | 1.31251 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129608 | 84123 | 0.739995 | 0.0117214 | 129608 | 84123 | 0 |
| 1 | 129450 | 83593 | 1.01929 | 0.0115025 | 129450 | 83593 | 0 |
| 2 | 128231 | 77252 | 0.75079 | 0.0103655 | 128231 | 77252 | 0 |
| 3 | 128885 | 83231 | 1.31251 | 0.01134 | 128885 | 83231 | 0 |
| 4 | 128758 | 85013 | 0.650215 | 0.0119552 | 128758 | 85013 | 0 |
| 5 | 124739 | 77399 | 0.77648 | 0.0105395 | 124739 | 77399 | 0 |
| 6 | 128912 | 80610 | 0.757714 | 0.0107751 | 128912 | 80610 | 0 |
| 7 | 129350 | 80763 | 0.885013 | 0.0109481 | 129350 | 80763 | 0 |
| 8 | 126800 | 77064 | 0.882792 | 0.0103182 | 126800 | 77064 | 0 |
| 9 | 124679 | 78602 | 1.17987 | 0.0108278 | 124679 | 78602 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 8s | 10 (1) | 436 | 727 | 11.75 | 8.32 | 4.13 | 26.95 | 2,721.1 | 3,775 |
