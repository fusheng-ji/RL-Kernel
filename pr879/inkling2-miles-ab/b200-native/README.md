# Inkling 2 Mini, Miles native arm, 8×B200

Written by `rl_engine/validation/models/inkling2/miles_run_report.py` and
`miles_ab_summary.py` (branch `test/inkling2-miles-native-strict`, commit cab48e08a).

| File | Run |
| --- | --- |
| `run100_e2e.json` | 100-step run, per-step selected-token counts (`validate_pair` input) |
| `run100_perf.json` | same run, per-step time, latency, memory (`compare_performance` input) |
| `run10_a_perf.json`, `run10_b_perf.json` | two clean 10-step runs (noise line) |
| `summary_native_b200.json` | `miles_ab_summary` over the above; strict arm pending |

Miles `1e1d3fe8`, SGLang `99f0be56`, BF16 weights from the Miles converter, EP8, SGLang TP1.
