# Kimi-K3.1-Pro in Miles, every operator strict (v5), B200

FP32 log-prob bits of every compared token from three runs on the released 93-layer checkpoint, 4 × 8 B200, with the launch
arguments and phase times. `python3 verify.py` recomputes the numbers below (needs numpy).

| Run | Rollouts | Tokens with different bits |
|---|---:|---:|
| `native-a`: stock Miles | 4 | 3,842,092 of 4,132,219 |
| `native-b`: stock Miles, same data and seed | 4 | 3,828,315 of 4,118,826 |
| `strict`: RL-Kernel v5, 10 adapter updates | 11 | **0 of 11,226,003** |

Strict ÷ native time, medians over steps 1 to 3 (whole step: 1 and 2, checkpoint saves taken out): whole step 0.98×, rollout 1.19×,
training 0.58×, weight sync 1.01×.

- `rolloutNN.npz`: `rollout_logp_bits` and `trainer_logp_bits` (uint32, FP32 bit patterns, responses one after another), plus
  `sample_index`, `prompt_len` and `response_len` for each response.
- `steps.json`: per-rollout counts and phase times in seconds. `launch.json`: Miles arguments and switches, with paths removed.
- The runs are separate jobs on different nodes and days. There is one strict run, and the native runs used an earlier RL-Kernel
  commit, so differences of a few percent are not a claim.
- Native run A was stopped after 4 rollouts. Native run B ran out of GPU memory in its fifth weight sync.
- The Miles of the strict run has one constant changed: `CELL_TICK_TIMEOUT_SECONDS` is 600 instead of 120.
- Equal bits compare the forward only. They don't validate the gradients. RL-Align/RL-Kernel pull requests 1062 and 1701 have that check.
- Code of the strict run: `af1efb3af0dfcae9456f2431f902c2ed23bcd372` on `test-kimi-k31` (merge commit, no difference to the code that ran).
