# H100 results: RFC #420 H3 G6, actor TP4 x DP2 (D0-D3), handoff `e4fb54db3`

Run 2026-12-05 in the 2 x 4 holder `<JOB_6>` (node-a, node-b), one task at a time, both nodes held by this job only.
New checkouts: `<RLK2>` = RL-Kernel `1d27ead82` (built strict in place by D0), `<VO2>` = verl-omni fork `912cd2006`;
site file `<WORK>/site-dp2.env` = `<WORK>/site.env` with four lines changed: `RLK_W=<RLK2>`, `FORK_W=<VO2>`,
`export VLLM_CACHE_ROOT=<WORK>/cache-dp2/vllm`, `export TRITON_CACHE_DIR=<WORK>/cache-dp2/triton`. Scripts: round 1's
folder on the 100-step branch (`fb358aba9`), unchanged. Both nodes cleaned before every task (Ray stopped, `/tmp/g6<JOB>`
and `/tmp/r<JOB>` removed, no leftover process, 4 idle GPUs). Trees clean before and after; no NCCL variable set,
`PYTORCH_CUDA_ALLOC_CONF` unset; nothing installed; no file changed.

| Task | Time (CET) | Result |
|---|---|---|
| **D0** build + `test_h3_grid_actor.py` (node-a) | 05:23-05:27 | `build exit=0`, `_C` inside `<RLK2>` (torch 2.14.0+cu130, vLLM 0.33.0, H100); `92 passed`, `pytest exit=0`; the 7 `TestDataParallel` and 4 `TestG5InjectTarget` tests passed |
| **D1** G5 `--dp 2`, 8 ranks (replica 0 node-a, replica 1 node-b) | 05:27-05:49 | four rows exit 0. `dp2_928`, `dp2_928_fast`, `dp2_recipe_fast` (with repeat): `pass` true on 8 of 8 ranks, `every_canonical_tensor_is_held` true, `dp_rank` 0 on ranks 0-3 and 1 on ranks 4-7, 674 tensors and gradients compared per step. Control `inject_dp2_928`: rank 5 fails only (`block_grads_mismatched` `["17.attn.to_v.A"]` at step 0, `inject.reported_here` true), ranks 0-4, 6, 7 pass. Grid seconds at step 2: 3.32 / 3.27 / 4.47 s (928 / 928 fast / recipe fast); peak 21.4 / 21.4 / 21.7 GiB per rank |
| **D2** G6 R/R `rr-fast`, TP4 x DP2, 8 steps (`TAG=d2`) | 05:49-06:23 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true, every mismatch and `logprob_abs_diff_max` 0 on every step; `argv.txt` has `...rl_kernel_h3.cp=1 ...rl_kernel_h3.dp=2`. Medians steps 2-8: step **123.22 s** (gen 50.08, old_log_prob 13.89, update_actor 52.45, update_weights 5.37). Peak 78,897 MiB (node-a) / 71,897 MiB (node-b) |
| **D3** same, `dp=1` (`TAG=d3`), same-day pair | 06:23-07:05 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true, 0 on every step. Medians: step **193.42 s** (gen 48.16, old_log_prob 23.95, update_actor 113.64, update_weights 4.76). Peak 77,641 / 70,643 MiB |

D2 against D3: step 0.64 x (-36 %), `update_actor` 0.46 x, `old_log_prob` 0.58 x; peak +1,256 MiB on node-a.
`D1/<row>/` holds `report.json` and `run.log` (no `export/`); `D2/`, `D3/` as round 1's `P<n>/` (no `out/`, `lora-sync/`);
`.out` files in `outs/`. No `not-green-attempts/`.
