# H100 results: RFC #420 H3 G6 after perf round 5, actor TP4 x DP2 (E0-E4), handoff `5602a7708`

Run 2026-12-08 in the 2 x 4 holder `<JOB_7>` (node-a, node-b), one task at a time; E1-E4 with both nodes held by this
job only. New checkouts: `<RLK3>` = RL-Kernel `f073b239c` (built strict in place by E0), `<VO3>` = verl-omni fork
`d87ba1393`; site file `<WORK>/site-perf5.env` = `<WORK>/site.env` with the README's four lines changed. E3 ran on the
DP2 round's `<RLK2>` (`1d27ead82`) / `<VO2>` (`912cd2006`) / `site-dp2.env` as they were. Scripts: round 1's folder on
the 100-step branch (`fb358aba9`), unchanged. Both nodes cleaned before every 2 x 4 task (Ray stopped, no leftover
process, 4 idle GPUs). Trees clean before and after; no NCCL variable set, `PYTORCH_CUDA_ALLOC_CONF` unset; nothing
installed; no file changed.

| Task | Time (CET) | Result |
|---|---|---|
| **E0** build + the eight test files (node-a) | 01:49-02:19 | `build exit=0` (`csrc/cuda/h3/fp32_fused.cu` compiled), `_C` inside `<RLK3>` (torch 2.14.0+cu130, vLLM 0.33.0, H100); `632 passed, 2 skipped`, `pytest exit=0`; the 2 skips are the 8-GPU tests of `test_h3_parallel_model.py` (`needs 8 GPUs`) |
| **E1** G5 `--dp 2`, 8 ranks (replica 0 node-a, replica 1 node-b) | 02:23-02:51 | five rows exit 0. `dp2_928`, `dp2_928_fast`, `dp2_recipe_fast`, `dp2_928_fast_cap8` (with repeat): `pass` true on 8 of 8 ranks, `every_canonical_tensor_is_held` true, `dp` 2, `dp_rank` 0 on ranks 0-3 and 1 on ranks 4-7, 674 tensors and 674 gradients compared per step. Control `inject_dp2_928`: rank 5 fails only (`block_grads_mismatched` `["17.attn.to_v.A"]` at step 0, `inject.reported_here` true), ranks 0-4, 6, 7 pass. Grid seconds at step 2: 2.42 / 2.59 / 3.33 / 2.73 s (928 / 928 fast / recipe fast / 928 fast cap 8 MiB); peak 19.9 / 19.9 / 20.2 / 19.2 GiB per rank |
| **E2** G6 R/R `rr-fast`, TP4 x DP2, 8 steps, new head (`TAG=e2`) | 02:51-03:24 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true, every mismatch and `logprob_abs_diff_max` 0 on every step (192 rollout and 96 training digests compared per step); launcher line has `rl_kernel_h3.tp=4`, `cp=1`, `dp=2`, `rollout_tp=0`, config `'dp': 2`. Medians steps 2-8: step **88.89 s** (gen 39.11, old_log_prob 10.23, update_actor 33.92, update_weights 4.94). Peak 78,875 MiB (node-a) / 72,001 MiB (node-b) |
| **E3** same on the #942 head (`<RLK2>`/`<VO2>`, `TAG=e3`), same-day pair | 03:24-03:59 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true, 0 on every step; launcher line has `rl_kernel_h3.cp=1`, `dp=2`. Medians: step **118.43 s** (gen 50.16, old_log_prob 13.83, update_actor 47.59, update_weights 5.15). Peak 78,609 / 71,611 MiB |
| **E4** E2 with `rollout.free_cache_engine=False` (`TAG=e4`) | 04:00-04:25 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true, 0 on every step; `free_cache_engine=False` in the launcher line. Medians: step **82.46 s** (gen 36.06, old_log_prob 10.17, update_actor 33.04, update_weights 1.84). Peak 80,011 / 72,235 MiB |

E2 against E3 (same day): step 0.75 x (-24.9 %), `gen` 0.78 x, `old_log_prob` 0.74 x, `update_actor` 0.71 x;
peak +266 MiB on node-a. E2 against the DP2 round's D2 (123.22 s): 0.72 x. E4 against E2: step 0.93 x (-7.2 %),
`gen` 36.06 against 39.11, `update_weights` 1.84 against 4.94; peak +1,136 MiB on node-a.
`E1/<row>/` holds `report.json` (all 8 ranks) and `run.log` (no `export/`); `E2/`, `E3/`, `E4/` as round 1's `P<n>/`
(no `out/`, `lora-sync/`); `.out` files in `outs/`. No `not-green-attempts/`.
