# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1269495 | 356900 | 1.99981 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 434299 | 0 | 107960 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129618 | 0 | 0 | 0 | 129618 | 0 | 0 |
| 1 | 128907 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 129487 | 12138 | 0.693832 | 0.00224489 | 99687 | 0 | 0.230139 |
| 3 | 128713 | 65536 | 1.26562 | 0.0125562 | 0 | 0 | 1 |
| 4 | 127556 | 61270 | 0.624996 | 0.0117359 | 9891 | 0 | 0.922458 |
| 5 | 125141 | 65969 | 0.996696 | 0.0150548 | 0 | 0 | 1 |
| 6 | 125548 | 12489 | 0.991932 | 0.00267784 | 99257 | 0 | 0.20941 |
| 7 | 126627 | 65282 | 1.11547 | 0.0148137 | 0 | 0 | 1 |
| 8 | 125582 | 13896 | 1.24935 | 0.00438292 | 95846 | 0 | 0.236786 |
| 9 | 122316 | 60320 | 1.99981 | 0.0180542 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 17s | 10 (1) | 450 | 736 | - | 6.22 | 2.70 | 22.65 | - | 5,192 |
