# AReaL train/rollout consistency (sync)

| arm | verdict | steps | compared tokens | mismatching | max abs diff |
| --- | --- | ---: | ---: | ---: | ---: |
| native | REPORT_ONLY | 10 | 1274889 | 806236 | 1.41101 |

## native

- no issues

| step | compared | mismatching | max abs diff | avg abs diff | same-version | same mismatching | stale fraction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 129224 | 83107 | 0.662857 | 0.0116255 | 129224 | 83107 | 0 |
| 1 | 128971 | 82453 | 0.918511 | 0.0113092 | 128971 | 82453 | 0 |
| 2 | 128867 | 78089 | 0.969148 | 0.0105704 | 128867 | 78089 | 0 |
| 3 | 130291 | 84416 | 1.41101 | 0.0116204 | 130291 | 84416 | 0 |
| 4 | 127666 | 83962 | 0.735303 | 0.0119701 | 127666 | 83962 | 0 |
| 5 | 124969 | 77895 | 1.05875 | 0.0107903 | 124969 | 77895 | 0 |
| 6 | 126934 | 78833 | 0.849206 | 0.0106237 | 126934 | 78833 | 0 |
| 7 | 126980 | 79134 | 0.998249 | 0.0109459 | 126980 | 79134 | 0 |
| 8 | 127398 | 78884 | 0.83005 | 0.0104644 | 127398 | 78884 | 0 |
| 9 | 123589 | 79463 | 0.550389 | 0.0105907 | 123589 | 79463 | 0 |

## Performance (steady state, first step skipped)

| arm | mode | vLLM | graph evidence | steps (skip) | startup s | elapsed s | rollout s | train s | recompute s | step s | tok/GPU/s | vLLM gen tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | sync | graph | FULL_DECODE_ONLY, capture 7s | 10 (1) | 433 | 680 | 11.55 | 5.41 | 2.26 | 21.98 | 2,758.0 | 4,688 |
