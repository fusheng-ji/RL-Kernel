# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1273477 | 301883 | 1.26508 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 522618 | 0 | 197536 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 130435 | 0 | 0 | 0 | 130435 | 0 | 0 |
| 1 | 128457 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 129147 | 10238 | 0.497944 | 0.0019311 | 102712 | 0 | 0.204689 |
| 3 | 128932 | 64955 | 0.744129 | 0.0121747 | 0 | 0 | 1 |
| 4 | 127312 | 14735 | 0.62011 | 0.00294117 | 94198 | 0 | 0.260101 |
| 5 | 123915 | 63168 | 0.999763 | 0.0136375 | 0 | 0 | 1 |
| 6 | 126912 | 11437 | 0.985367 | 0.00233112 | 99140 | 0 | 0.218829 |
| 7 | 127716 | 62585 | 0.908104 | 0.0131491 | 0 | 0 | 1 |
| 8 | 126543 | 13990 | 1.05053 | 0.00333443 | 96133 | 0 | 0.240314 |
| 9 | 124108 | 60775 | 1.26508 | 0.0149437 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 453 | 694 | - | 6.87 | 2.97 | 20.86 | - | 4,863 |
