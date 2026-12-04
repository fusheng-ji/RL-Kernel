# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1274507 | 311186 | 1.33501 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 497274 | 0 | 207383 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129746 | 0 | 0 | 0 | 129746 | 0 | 0 |
| 1 | 128842 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 128881 | 13603 | 0.692825 | 0.00251425 | 93661 | 0 | 0.273275 |
| 3 | 129448 | 67471 | 1.11055 | 0.0124707 | 0 | 0 | 1 |
| 4 | 127314 | 13703 | 0.561218 | 0.0026951 | 95926 | 0 | 0.24654 |
| 5 | 125783 | 62282 | 1.02969 | 0.0127739 | 0 | 0 | 1 |
| 6 | 126904 | 11164 | 0.599464 | 0.00228607 | 97904 | 0 | 0.228519 |
| 7 | 127904 | 60522 | 0.761051 | 0.0124804 | 0 | 0 | 1 |
| 8 | 126341 | 19162 | 1.00883 | 0.00461455 | 80037 | 0 | 0.3665 |
| 9 | 123344 | 63279 | 1.33501 | 0.0147054 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 18s | 10 (1) | 456 | 689 | - | 6.24 | 3.09 | 20.02 | - | 5,969 |
