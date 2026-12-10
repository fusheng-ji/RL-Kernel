# AReaL training-outcome report

Protocol areal-dense-v0 0.1.0 (proposal) (`protocol_v0_pilot_a_seeds.yaml`). Primary benchmark math500; final score = mean of the last 3 evaluations within the step budget; time-to-target = first of 3 consecutive evaluations at or above the target (censored if not confirmed); clock `launch_to_step_end_minus_eval_and_save` (start-up reported separately); GPU-hours = clock x all GPUs.

Held-out scores: `dapo_answer_line_math_verify_v1` (targets and margins); the strict `dapo_answer_line_v1` score is in `per_eval.csv` (`score_strict`).

† = run deviates from the protocol (smoke or calibration settings).

## pilot_a (async)

- target math500: 0.749 (s0 0.4190 + 0.8 x (B0 final 0.8312 - s0))
- target aime2024: 0.211 (s0 0.0240 + 0.8 x (B0 final 0.2583 - s0))

| Mode | Quality at fixed budget | Steps-to-target | Time-to-target | GPU-hours-to-target | Stability | Step time vs native |
|---|---|---:|---:|---:|---|---:|
| Native (async) | math500 0.831; aime2024 0.258; n=1 | 30 (1/1 reached) | 0.33 h | 2.7 | 9 events, drawdown 0.119, 0/1 failed | 1.00x |
| Strict (async) | math500 0.835 (within margin); aime2024 0.266 (within margin); n=1 | 30 (1/1 reached) | 0.47 h | 3.7 | 9 events, drawdown 0.073, 0/1 failed | 1.11x [1.05, 1.17] |

Pilot decision: **no_gain** []

Step time = steady-state mean per-update wall time (first update skipped, checkpoint and eval time removed); interval = 95 % bootstrap over updates.

## Runs

| run | arm | phase | mode | seed | status | steps | start-up s | final math500 | final aime2024 | final gsm8k | math500 steps / h to target | step s | lag0 | mean lag | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_a-B0-s2 | B0 | pilot_a | async | 2 | completed | 300/300 | 298 | 0.831 | 0.258 | 0.943 | 30 / 0.33 | 66.18 | 0.100 | 1.03 | 9 |
| pilot_a-B1-s2 | B1 | pilot_a | async | 2 | completed | 300/300 | 319 | 0.835 | 0.266 | 0.940 | 30 / 0.47 | 73.29 | 0.106 | 1.07 | 9 |

