# Inkling 2 Mini, Miles + RL-Kernel strict trainer at 1 and 10 steps, 8×B200

The same recipe, image, weights and switches as arm B in `../b200-strict` (Miles `1e1d3fe8`, SGLang
`99f0be56` with the partial-load patch, EP8, SGLang TP1, `rl_engine/` and `tests/` trees of #1048 at
`ab5314692`, `ARITH=v3`), run for 1 step and for 10 steps. The rollout is native SGLang.

| File | Content |
| --- | --- |
| `b200_strict_{1,10}_e2e.json`, `b200_strict_{1,10}_perf.json` | reports from the #1048 collector (`e9fc80574`) |
| `e3_gates_{1,10}.json` | gate file written by each job: `train_ok`, `env_ok`, `readback_ok`, `contract_ok`, all true |
| `strict_launch_env_{1,10}.txt` | launch provenance: strict environment, RL-Kernel commit and trees, Miles commit |

The rollout is native, so rollout and trainer logprobs differ (about 90 % of selected tokens, as in the
first 10 steps of the 100-step run). The 1-step perf report has no samples because step 0 is warm-up.
There is no native 1- or 10-step dump on B200, so there is no paired native report.

Local paths are written as `<RUN>` and `<RLK>`, the scheduler job id as `<JOB>`.
