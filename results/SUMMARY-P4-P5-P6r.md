# H100 results: RFC #420 H3 G6 P4, P5 (optional rows) and P6r, on top of round 1 (`e79eebc4f`)

Run 2026-12-04 in the 2 x 4 holder `<JOB_6>`, one task at a time, both nodes (P6r: node-a only) held by this job only.

P4 and P5 as round 1's README `run` (`rr-ieee p4`, `pp-sdpa p5`, round 1's scripts), each on its own `<RLK>` checkout at
`fc1e49437` (`<WORK>/rlk-p4`, `<WORK>/rlk-p5`) and its own site file `<WORK>/site-p4.env` / `<WORK>/site-p5.env`: a copy
of `<WORK>/site.env` with three lines changed or added (owner 2026-12-04): `RLK_W=<WORK>/rlk-<X>`,
`export VLLM_CACHE_ROOT=<WORK>/vllm-cache-<X>`, `export TRITON_CACHE_DIR=<WORK>/triton-cache-<X>`. `env.txt`:
`imports from the checkouts: True`. Both nodes checked clean before each task. Trees clean before and after; no NCCL
variable, `PYTORCH_CUDA_ALLOC_CONF` unset; nothing installed; no file changed.

| Task | Time (CET) | Result |
|---|---|---|
| **P4** rr-ieee, 8 steps | 17:11-18:01 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true, every mismatch and `logprob_abs_diff_max` 0 on every step, `rlk_digests_compared` 192. Medians steps 2-8: step 206.53 s (gen 55.51, old_log_prob 25.98, update_actor 119.24, update_weights 5.02). Peak 70,623 / 77,373 MiB |
| **P5** pp-sdpa, 8 steps | 20:31-21:02 | `train exit=0`, steps 1-8. Medians steps 2-8: step 72.87 s (gen 30.13, old_log_prob 9.90, update_actor 25.41, update_weights 5.97). Peak 61,199 / 52,169 MiB. `logprob_abs_diff_max` per step 2.6e-5 to 1.26e-4, `logprob_abs_diff_mean` 6.9e-6 to 2.9e-5 (reported) |
| **P6r** P6's `omni-stock` and `rlk` arms at `g6`, a second job (Wenbo 2026-12-04) | 21:24-21:39 | both `exit=0`, 4 timed requests each; table below |

P6r: round 1's `gen_bench.sbatch` arms (run from the round-3 checkout's scripts `32c82be5f`, identical for these two arms
and also writing `host_mem_used_MiB.txt`), `TAG=p6r ARMS="omni-stock rlk" SHAPES=g6`, `<WORK>/site.env` (round 1's
`<RLK>`, rebuilt in place by the `rlk` arm; `status/` shows it clean before and after), one node step on node-a with its
4 GPUs (node-b ran another task meanwhile), node-a checked clean before.

| arm | median_s | warmup_s | min / max s | peak MiB | round 1 P6 (median / warmup) |
|---|---|---|---|---|---|
| omni-stock | 2.216 | 25.62 | 2.141 / 2.235 | 40,171 | 2.136 / 28.584 |
| rlk | 4.362 | 10.292 | 3.585 / 4.453 | 41,835 | 4.336 / 9.877 |

rlk / omni-stock: 1.97 (round 1: 2.03). `.out` files in `outs-p4-p5-p6r/`. No `not-green-attempts/`.
