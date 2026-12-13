# Inkling 2 Mini, Miles native vs Miles + RL-Kernel strict trainer, 8×B200

100 Miles GRPO steps per arm, same recipe file and arguments, same image (Miles `1e1d3fe8`,
SGLang `99f0be56` with the partial-load patch), same BF16 weights, EP8, SGLang TP1.
Arm A (native) is the run in `../b200-native`; arm B turns the strict trainer on through
`RL_KERNEL_INKLING2_*` only (code: `rl_engine/` and `tests/` trees of #1048 at `ab5314692`,
`ARITH=v3`). The rollout of arm B is native SGLang.

| File | Content |
| --- | --- |
| `b200_native_100_e2e.json`, `b200_native_100_perf.json` | arm A, rebuilt with the #1048 collector (`e9fc80574`); identical to `../b200-native/run100_e2e.json` in every field and row |
| `b200_strict_100_e2e.json`, `b200_strict_100_perf.json` | arm B, same collector, with the per-step readback fields (`fallback_free`, `logical_visits`, `contract_agrees`, `arith`, `ptxas`) |
| `summary_b200.json` | `miles_ab_summary` over both arms: `validate_pair`, `compare_performance` |
| `strict_launch_env.txt` | arm B launch provenance: strict environment, RL-Kernel commit and trees, Miles commit |
| `e3_gates.json` | `e3_gates.py` (handoff `df6261186`) over arm B: `train_ok`, `env_ok`, `readback_ok`, `contract_ok`, all true |
| `e3_gates_as_written.json` | the gate file the job wrote: `env_ok` false only because shell tracing in the launch wrapper put a trace line in front of each recorded value in `strict_launch_env.txt` (`rlk`, `rlk_status`, the two trees); the values themselves are the ones above. `e3_gates.json` is the same script on the same files with those trace lines removed |

`validate_pair` reports `strict_zero_mismatch: false`: arm B makes only the trainer strict, so
rollout and trainer logprobs still differ (85.7 % of selected tokens; arm A: 100 % by bits, 86.1 % by value).

Local paths are written as `<RUN>` and `<RLK>`, the scheduler job id as `<JOB>`.
