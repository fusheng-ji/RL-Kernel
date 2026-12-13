# H100 results: H3 G6 S2 again with the provider token refiner pinned to math SDPA (S2r), 2 x 4 H100

Handoff `handoff/h100-h3-g6-strict-s2r-20261213` at `48454f7b6`. `<RLK9>` = a new worktree at its parent `a3c3cc5ff` (the
fix), built in place by the G6 job (`R1/build.log`: `_C` and `_H3_C` built in `<RLK9>`); `<VO3>` = `d87ba13`, unchanged;
round 1's scripts (`h3-g6-e2e-20261202/scripts`) unchanged; `site-s2r.env` = `site-c.env` with exactly the README's three
lines changed (`RLK_W=<RLK9>`, new `cache-s2r/` vLLM and Triton caches). All trees clean before and after
(`G6-S2r-status-before.txt` / `-after.txt`). One 2 x 4 H100 job (node-a, node-b), both nodes exclusive with 4 idle GPUs
each, 2026-12-13; R1 06:55-07:29 CET, R2 07:29-07:54 CET. No NCCL variables, nothing installed, each task ran once.

| Task | Command | Exit | Result |
|---|---|---|---|
| R1 | `ARM=rr-fast TAG=r1 ACTOR_DP=2 G6_EXTRA="<X>.strict_boundaries=False <X>.refiner_lora=False"`, 8 steps | 0 (`train_rc.txt`) | **green.** Steps 1-8 logged; `rr_gate_pass` true at every step; 0 velocity and 0 mean mismatches at every step (192 rollout digests and 96 training-pass digests compared per step); `logprob_abs_diff_max` 0 at every step. Medians over steps 2-8 (s): step 70.62, gen 28.01, old_log_prob 7.91, update_actor 27.14, update_weights 4.86. Peak MiB per GPU: node-a 74,917 / 79,879 / 72,103 / 71,687, node-b 71,079 / 71,495 / 71,495 / 71,079. The strict round's S2 (same settings on `<RLK8>`): not green from step 3 |
| R2 | as R1 without `G6_EXTRA` (the recipe's LoRA, `refiner_lora=True`) | 0 | **green.** Steps 1-8; `rr_gate_pass` true and 0 mismatches at every step (192 / 96 digests per step); `logprob_abs_diff_max` 0. Medians (s): step 71.53, gen 28.48, old_log_prob 8.17, update_actor 28.52, update_weights 5.08 (round D's D1: 71.76). Peak MiB per GPU: node-a 75,119 / 80,079 / 72,303 / 71,887, node-b 71,807 / 72,223 / 72,223 / 71,807 (D1: 79,999) |

Notes:
- `argv.txt` (R1): both overrides are present, but not at the end: round 1's launcher places `G6_EXTRA` before its own
  `attention=fa4 cp_mode=ulysses lora_gemm=fast` overrides, as in the strict round. R2's `argv.txt` has no
  `strict_boundaries` / `refiner_lora` override.
- `build_check.log` is empty in both runs, as in the earlier rounds; the build lines are in `build.log`.
- Each step also logs `rlk_train_digests_skipped: 96`, as in the strict round's S1.
