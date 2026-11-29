# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1270345 | 783353 | 1.96241 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| native | 199010 | 127885 | 69093 | 45356 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129917 | 82529 | 0.749689 | 0.0113953 | 129917 | 82529 | 0 |
| 1 | 129654 | 83743 | 0.714965 | 0.0115949 | 0 | 0 | 1 |
| 2 | 128407 | 78145 | 0.65985 | 0.0105006 | 45417 | 28719 | 0.646304 |
| 3 | 128174 | 84672 | 1.91827 | 0.0129364 | 0 | 0 | 1 |
| 4 | 127380 | 83913 | 0.823726 | 0.0127017 | 23676 | 16637 | 0.814131 |
| 5 | 124604 | 77771 | 1.96241 | 0.0166558 | 0 | 0 | 1 |
| 6 | 126181 | 74723 | 0.998001 | 0.0129796 | 0 | 0 | 1 |
| 7 | 126856 | 75361 | 1.08169 | 0.0130255 | 0 | 0 | 1 |
| 8 | 126681 | 71893 | 1.78621 | 0.0164788 | 0 | 0 | 1 |
| 9 | 122491 | 70603 | 1.69727 | 0.0178649 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | async | graph | FULL_DECODE_ONLY, capture 8s | 10 (1) | 438 | 641 | - | 8.25 | 4.36 | 16.97 | - | 6,915 |
