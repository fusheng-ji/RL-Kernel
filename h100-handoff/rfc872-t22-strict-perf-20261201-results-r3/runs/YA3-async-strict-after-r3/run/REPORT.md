# AReaL train/rollout consistency (async)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| rlkernel | PASS | 10 | 1277328 | 308506 | 1.94664 |

| arm | same-version tokens | same-version mismatching | mixed-seq same-version tokens | mixed mismatching |
| --- | ---: | ---: | ---: | ---: |
| rlkernel | 509150 | 0 | 172325 | 0 |

## rlkernel

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129725 | 0 | 0 | 0 | 129725 | 0 | 0 |
| 1 | 129715 | 0 | 0 | 0 | 0 | 0 | 1 |
| 2 | 128820 | 10909 | 0.717323 | 0.00201558 | 101073 | 0 | 0.215394 |
| 3 | 130510 | 65125 | 0.808777 | 0.0122024 | 0 | 0 | 1 |
| 4 | 128916 | 17621 | 0.49371 | 0.00340764 | 91035 | 0 | 0.293843 |
| 5 | 124310 | 62718 | 1.19542 | 0.0131314 | 0 | 0 | 1 |
| 6 | 126505 | 12470 | 0.724655 | 0.00247454 | 96472 | 0 | 0.237406 |
| 7 | 127662 | 60072 | 1.94664 | 0.0121646 | 0 | 0 | 1 |
| 8 | 126374 | 15423 | 1.18727 | 0.00346485 | 90845 | 0 | 0.281142 |
| 9 | 124791 | 64168 | 1.66872 | 0.0160057 | 0 | 0 | 1 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rlkernel | async | graph | FULL_DECODE_ONLY, capture 17s | 10 (1) | 453 | 722 | - | 6.45 | 3.00 | 20.64 | - | 4,951 |
