# H100 results: H3 G6 strict S1 + S2 (handoff `bf56fe16c`, `h100-handoff/h3-g6-strict-20261211/`)

One 2 x 4 H100 allocation (<CLUSTER>, both nodes exclusive, 4 idle GPUs each), 2026-12-13 03:02-03:55 CET, S1 then S2 on the same two nodes.
Round 1 scripts unchanged, round C/D `site-c.env`, `<RLK8>` = `rlk-qauto` `f9ff5b920`, verl-omni `d87ba13`; all checkouts clean before and
after (`G6-strict-status-before.txt` / `-after.txt`). G6 `rr-fast`, TP4 x DP2 (`ACTOR_DP=2`), 8 steps, C1 plus `G6_EXTRA`
(`<X>` = `actor_rollout_ref.actor.rl_kernel_h3`). No `NCCL_*` variable set; `PYTORCH_CUDA_ALLOC_CONF` not set. Nothing installed.

| Task | Result |
|---|---|
| **S1** `<X>.strict_boundaries=True <X>.refiner_lora=False` (`S1/`) | **green**: `train_rc` exit 0, steps 1-8, `rr_gate_pass` true on every step: 0 velocity / mean mismatch (rollout and training pass), 1,536 rollout digests compared, `logprob_abs_diff_max` 0. Medians of steps 2-8: step 69.85 s (gen 27.98, old_log_prob 8.14, update_actor 27.48, update_weights 4.95). Peak per GPU: node-a 73,727 / 78,997 / 71,221 / 70,805 MiB, node-b 70,779 / 71,221 / 71,195 / 70,805 MiB. No start-up refusal, no traceback. |
| **S2** `<X>.strict_boundaries=False <X>.refiner_lora=False` (`S2/`) | **not green**: `train_rc` exit 0, steps 1-8, no traceback, but `rr_gate_pass` false: rollout velocity / mean mismatch per step 1-8 = 24, 12, 96, 96, 96, 96, 96, 96 (of 192 digests each); training-pass velocity / mean mismatch 0, 0, then 48 at steps 3-8; `logprob_abs_diff_max` 7.5e-06, 4.07e-05, 4.70e-05, 1.06e-04, 5.53e-05, 3.40e-05, 4.07e-05, 3.43e-05 (`train.log` step lines 1390, 1471, 1486, 1588, 1602, 1700, 1713, 1775). Medians of steps 2-8: step 70.62 s (gen 30.58, old_log_prob 8.04, update_actor 26.17, update_weights 5.05). Peak: node-a 74,311 / 79,273 / 71,497 / 71,081 MiB, node-b 71,081 / 71,497 / 71,497 / 71,081 MiB. Run to the end as the README says; not rerun. |
| **S1 / S2** (same day, same nodes) | 69.85 / 70.62 = **0.989** |

Notes:
- `argv`: both overrides are in the launcher argv, but not at its end (round 1's `run_arm.sh` puts `G6_EXTRA` before the launcher's own keys).
- `S1-strict-lines.txt` (`grep -n "strict_boundaries" train.log | head -20`): line 81 the launcher; line 215 the actor's `rl_kernel_h3`
  config, `'strict_boundaries': True` (`refiner_lora` False there); line 365 the ref's `rl_kernel_h3` config, `'strict_boundaries': False`,
  `refiner_lora` True (the overrides address the actor only). In S2 both lines read `False`.
- `outs/` are the runner's `srun` outputs; `G6-strict-tasks.txt` the runner's task log. No not-green attempts besides S2 itself.
