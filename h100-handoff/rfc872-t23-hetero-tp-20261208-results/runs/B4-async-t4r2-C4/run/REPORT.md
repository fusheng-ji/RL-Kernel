# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1277919 | 472804 | 1.80696 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 199999 | 0 | 70571 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129428 | 0 | 0 | 0 | 129428 | 0 | 0 |
| 1 | 130451 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 129139 | 47991 | 0.717743 | 0.00881187 | 18750 | 0 | 0.854808 |
| 3 | 128767 | 69519 | 0.809341 | 0.0131095 | 0 | 0 | 1 |
| 4 | 126153 | 56749 | 1.22495 | 0.0109985 | 16039 | 0 | 0.872861 |
| 5 | 125537 | 66558 | 1.29959 | 0.0161641 | 0 | 0 | 1 |
| 6 | 128906 | 55257 | 1.43926 | 0.0123314 | 18313 | 0 | 0.857935 |
| 7 | 128756 | 64441 | 1.37782 | 0.0137885 | 0 | 0 | 1 |
| 8 | 126356 | 51732 | 1.34877 | 0.0141857 | 17469 | 0 | 0.861748 |
| 9 | 124426 | 60557 | 1.80696 | 0.0160232 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 43s | 10 (1) | 483 | 701 | - | 7.08 | 2.92 | 15.02 | - | 4,170 |
