# H100 results: RFC #420 H3 G6 for 100 training steps (L1 R/R rr-fast, L2 P/P pp-fa3), handoff `fb358aba9`

Run 2026-12-04 in the 2 x 4 holder `<JOB_6>` (node-a, node-b), one task at a time, both nodes held by this job only.
Each task on its own `<RLK>` checkout at `fc1e49437` (`<WORK>/rlk-l1`, `<WORK>/rlk-l2`), built strict in place by the job,
and its own site file `<WORK>/site-l1.env` / `<WORK>/site-l2.env`: a copy of `<WORK>/site.env` with three lines changed
or added (owner 2026-12-04): `RLK_W=<WORK>/rlk-<X>`, `export VLLM_CACHE_ROOT=<WORK>/vllm-cache-<X>`,
`export TRITON_CACHE_DIR=<WORK>/triton-cache-<X>`. `env.txt`: `imports from the checkouts: True` (`_C` inside the
task's own checkout). `<VERL_OMNI_RLK>` `fe69a89`, scripts `<HW100>` = `fb358aba9`, `STEPS=100
G6_EXTRA=trainer.total_epochs=25`. Before each task both nodes were checked clean (Ray stopped, `/tmp/g6<JOB>` and
`/tmp/r<JOB>` removed, no leftover process, 4 idle GPUs). Trees clean before and after; no NCCL variable set,
`PYTORCH_CUDA_ALLOC_CONF` unset; nothing installed; no file changed.

| Task | Time (CET) | Result |
|---|---|---|
| **L1** rr-fast, `--time=08:00:00`, `TRAIN_TIMEOUT=27000` | 12-04 11:19-17:11 | **green**: `train exit=0`, `steps_logged` 1-100, `rr_gate_pass` true on all 100 steps (`rlk_velocity_mismatch`, `rlk_mean_mismatch`, `rlk_train_velocity_mismatch`, `rlk_train_mean_mismatch` and `logprob_abs_diff_max` 0 on every step, `rlk_digests_compared` 192 on every step). Medians steps 2-100: step 195.87 s (gen 51.08, old_log_prob 23.65, update_actor 113.91, update_weights 5.95). Peak per GPU 70,623 MiB (node-a) / 77,713 MiB (node-b) |
| **L2** pp-fa3, `--time=04:00:00` | 12-04 18:01-20:30 | `train exit=0`, `steps_logged` 1-100, the rollout on `_flash_3_varlen_hub`. Medians steps 2-100: step 74.99 s (gen 29.06, old_log_prob 13.13, update_actor 24.95, update_weights 5.92). Peak 59,159 / 66,881 MiB. `logprob_abs_diff_max` per step min 9.3e-6, median 2.6e-5, max 1.96e-4; `logprob_abs_diff_mean` min 3.1e-6, median 6.7e-6, max 4.1e-5 (reported, not gated) |

`argv.txt`: `trainer.total_epochs=25` is the first override after the launcher script; for L1 the R/R arm's own three
`actor_rollout_ref.actor.rl_kernel_h3.*` settings (attention, cp_mode, lora_gemm) follow it, for L2 it is the last
argument. Both runs went past step 60 to step 100, so the override reached the trainer. `/dev/shm` after L1: 600 MiB /
666 MiB of 378 GiB. No `not-green-attempts/`. `out/` and `lora-sync/` not sent. `.out` files in `outs/`.
