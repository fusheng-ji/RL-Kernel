# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1269303 | 802517 | 1.81276 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| native | 457736 | 292365 | 140051 | 92152 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129303 | 82907 | 0.775522 | 0.0115065 | 129303 | 82907 | 0 |
| 1 | 129766 | 83426 | 0.723594 | 0.0115013 | 0 | 0 | 1 |
| 2 | 128734 | 78136 | 0.555846 | 0.0103478 | 92612 | 57556 | 0.280594 |
| 3 | 129006 | 84993 | 1.07496 | 0.0120505 | 0 | 0 | 1 |
| 4 | 126785 | 83768 | 0.914758 | 0.0119587 | 82202 | 55563 | 0.351643 |
| 5 | 125276 | 78515 | 0.77379 | 0.0124111 | 0 | 0 | 1 |
| 6 | 125204 | 77914 | 0.754391 | 0.0111333 | 74726 | 47691 | 0.403166 |
| 7 | 127507 | 79934 | 0.687179 | 0.0119355 | 0 | 0 | 1 |
| 8 | 124803 | 75676 | 1.28363 | 0.0115662 | 78893 | 48648 | 0.36786 |
| 9 | 122919 | 77248 | 1.81276 | 0.0148338 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | async | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 429 | 628 | - | 5.36 | 2.39 | 16.36 | - | 6,493 |
