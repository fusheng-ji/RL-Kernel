# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 529849 | 190321 | 1.00826 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 96382 | 0 | 49543 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 46839 | 0 | 0 | 0 | 46839 | 0 | 0 |
| 1 | 61128 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 59386 | 32276 | 0.48687 | 0.0131004 | 0 | 0 | 1 |
| 3 | 43921 | 9282 | 1.00826 | 0.00491721 | 22098 | 0 | 0.496869 |
| 4 | 58458 | 31390 | 0.709152 | 0.012088 | 0 | 0 | 1 |
| 5 | 60207 | 31038 | 0.668663 | 0.0120351 | 0 | 0 | 1 |
| 6 | 50422 | 14698 | 0.5089 | 0.00722543 | 20110 | 0 | 0.601166 |
| 7 | 60413 | 32091 | 0.713436 | 0.0122036 | 0 | 0 | 1 |
| 8 | 54394 | 27334 | 0.564514 | 0.0115107 | 323 | 0 | 0.994062 |
| 9 | 34681 | 12212 | 0.564159 | 0.00854013 | 7012 | 0 | 0.797814 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 19s | 10 (1) | 462 | 637 | - | 2.84 | 1.14 | 10.20 | - | 6,305 |
