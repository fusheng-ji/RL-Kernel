# Gate note: RFC #428 baseline A (H100)

Results are staged as they came out of the run. Nothing was rerun or changed. The only edits are the redactions: paths became placeholders, for example the Python environment is now `<ENV>`.

## 1. The "file not found" gate in C fails if read literally

The README's C step requires `grep -rl "file not found" <OUT>/C/gap/logs <OUT>/C/gap.log` to print nothing. On H100 it prints four files, each with one match:

| File | Matches |
|---|---:|
| `C/gap/logs/rollout-primary-synthetic.log` | 1 |
| `C/gap/logs/rollout-repeat-synthetic.log` | 1 |
| `C/gap/logs/rollout-primary-gsm8k.log` | 1 |
| `C/gap/logs/rollout-repeat-gsm8k.log` | 1 |

The matching line is the same in all four files. Only the pid and timestamp differ. One example, with the path redacted:

```
(Worker_TP0 pid=2400364) WARNING 12-08 23:19:06 [fused_moe.py:1167] Using default MoE config. Performance might be sub-optimal! Config file not found at <ENV>/lib/python3.12/site-packages/vllm/model_executor/layers/fused_moe/configs/E=512,N=128,device_name=NVIDIA_H100.json
```

This is vLLM's fused-MoE warning. vLLM has no tuned kernel config for this MoE shape (E=512, N=128) on H100, so it falls back to its default config. The four matches appear only in the stock vLLM rollout steps (`rollout-primary` and `rollout-repeat`). The replay steps and `gap.log` have none.

Read literally, this gate is **not met**. The owner decides whether it counts as performance-only. The run did not retry C, change the environment or add a config file.

Every other C gate is met:
- `rc=0`;
- `report.json` has `rl_kernel_commit` `f763746cb2827eb27351faec59b3c5a5f5909ff4`, `tracked_tree_dirty: false`, and `settings.questions_sha256` `0432c7ff3faed784a47c1a218966f1d51676711910b3736adf135fc3bfa5a565`;
- both workloads have the four pairs under `all`;
- every group has `rollout_repeat`: synthetic `p512-b1`, `p512-b16`, `p512-b64`, and gsm8k `gsm8k-64`.

## 2. How the "run to run" row is pooled (we computed it; report.json has no pooled value)

`report.json` gives a pooled value under `workloads.<name>.all` for the four pairs. It has no pooled value for `rollout_repeat`, only one entry per group. For the "stock rollout, run to run (common prefix)" row in `SUMMARY.md`, we pooled the per-group means ourselves, weighted by each group's common-prefix token count:

```
pooled = sum_g( common_prefix.tokens_g * common_prefix.abs_delta.mean_g ) / sum_g( common_prefix.tokens_g )
```

The values come from `workloads.<name>.groups.<g>.rollout_repeat.common_prefix` in `C/gap/report.json`. To recompute them, run `pool_run_to_run.py` from this directory: `python3 pool_run_to_run.py C/gap/report.json`.

| Workload | Group | Sequences | Identical token sequences | Common-prefix tokens | Mean abs Δ logprob |
|---|---|---:|---:|---:|---:|
| synthetic | p512-b1 | 1 | 1 | 512 | 0.000000 |
| synthetic | p512-b16 | 16 | 0 | 778 | 0.041972 |
| synthetic | p512-b64 | 64 | 0 | 2293 | 0.041264 |
| **synthetic** | **pooled** | | | **3583** | **0.035521** |
| gsm8k | gsm8k-64 | 64 | 25 | 9514 | 0.005927 |
| **gsm8k** | **pooled** | | | **9514** | **0.005927** |

If B200 pooled this row another way, for example by averaging the group means without token weights, the numbers will not compare directly. Unweighted, synthetic would be (0 + 0.041972 + 0.041264) / 3 = 0.027745.
