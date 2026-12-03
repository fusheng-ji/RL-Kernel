# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1262079 | 775058 | 3.08648 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 128923 | 82959 | 0.844843 | 0.0116331 | 128923 | 82959 | 0 |
| 1 | 130118 | 83723 | 0.828587 | 0.011496 | 130118 | 83723 | 0 |
| 2 | 128118 | 77054 | 1.13136 | 0.0103766 | 128118 | 77054 | 0 |
| 3 | 129307 | 83483 | 3.08648 | 0.0115531 | 129307 | 83483 | 0 |
| 4 | 126681 | 82590 | 1.177 | 0.0117808 | 126681 | 82590 | 0 |
| 5 | 125431 | 76196 | 1.0648 | 0.0105702 | 125431 | 76196 | 0 |
| 6 | 125054 | 74730 | 1.03784 | 0.0104083 | 125054 | 74730 | 0 |
| 7 | 125640 | 75033 | 0.795093 | 0.0107925 | 125640 | 75033 | 0 |
| 8 | 122486 | 69444 | 0.856243 | 0.00995495 | 122486 | 69444 | 0 |
| 9 | 120321 | 69846 | 1.14664 | 0.0101841 | 120321 | 69846 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 432 | 677 | 11.25 | 5.39 | 2.27 | 21.68 | 2,800.4 | 3,234 |
