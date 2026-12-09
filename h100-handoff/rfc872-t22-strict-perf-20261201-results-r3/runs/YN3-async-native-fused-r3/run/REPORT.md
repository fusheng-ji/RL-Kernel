# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1270108 | 798879 | 1.47434 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| native | 459056 | 292306 | 138446 | 88841 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129354 | 83849 | 0.607273 | 0.0117734 | 129354 | 83849 | 0 |
| 1 | 129457 | 83943 | 0.787808 | 0.0115901 | 0 | 0 | 1 |
| 2 | 128423 | 78454 | 0.742746 | 0.0106685 | 93743 | 57556 | 0.270045 |
| 3 | 128878 | 82802 | 0.910848 | 0.01187 | 0 | 0 | 1 |
| 4 | 127598 | 83654 | 1.30029 | 0.0119991 | 79814 | 53580 | 0.374489 |
| 5 | 124350 | 75947 | 0.721635 | 0.012141 | 0 | 0 | 1 |
| 6 | 126223 | 77233 | 0.660412 | 0.0109886 | 74042 | 46568 | 0.413403 |
| 7 | 126929 | 78774 | 1.12882 | 0.0118946 | 0 | 0 | 1 |
| 8 | 125209 | 75776 | 1.47434 | 0.0112878 | 82103 | 50753 | 0.344272 |
| 9 | 123687 | 78447 | 1.08062 | 0.0135696 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | async | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 435 | 639 | - | 5.59 | 2.53 | 16.66 | - | 5,852 |
