# H100 results: MM-RoPE row in the H3 grid block (handoff `f2333240f`, code `6ff9e7b1f`)

Data only; the conclusions are the owner session's. Interim: R1 is done; R2 (G5) follows on a 2 × 4 allocation.

## Setup
- `git ls-remote`: `handoff/h100-h3-grid-rope-20261129` at `f2333240f156dfd3d0fbb9cadef47f1aed5c8310`; `<W>` is a detached worktree at its parent `6ff9e7b1f90e9249ce0f8afb5ca387f597dacf81` (on `e00224286`). `6ff9e7b1f` changes `rl_engine/validation/models/h3_tp.py`, `tests/models/minimax_h3/test_h3_parallel.py` and `docs/operators/h3-parallel.md`.
- `<E>`: the chain round's environment (torch 2.13.0+cu130, triton 3.7.1); `<PROVIDER>`: Diffusers `f53d552036a0d1bd5570782a39cd40cfabf112bc` on `PYTHONPATH`. No NCCL variable exported, nothing installed.
- Build on node-b of `<JOB_4>` (H100, 4 GPUs held by the step; node-a of the same job ran another task of ours, the #635 setup, on its own GPUs): `build_exit=0`; `env.txt`: `profile: h3-cuda-strict-v1`, `_C` inside `<W>`.
- `git status --porcelain --untracked-files=no`: empty before and after R1 (`status-before.txt`, `status-after-r1.txt`).

## R1: `pytest -v -p no:cacheprovider -rfs tests/models/minimax_h3 tests/ops/rope` (4 GPUs, 16:35–17:16Z)

`1 failed, 2454 passed, 96 skipped, 23 warnings, 1 error in 2479.40s (0:41:19)` (`R1/tests.txt`).

- The failure and the error are the two the README allows, both in `test_h3_qwen3vl_layer50.py` with `AttributeError: 'Qwen3VLVisionConfig' object has no attribute 'rope_parameters'`:
  - FAILED `test_restore_vision_rope_changes_nothing_without_the_patch`;
  - ERROR (setup) `test_loader_restores_vision_rope_under_sglang_patch[simulated]`.
- `test_h3_parallel.py` 79 passed, including the new `test_grid_block_runs_the_qk_norm_and_rope_rows_it_reports`; `test_h3_mm_rope.py` 87 passed; `test_h3_grid_actor.py` 73 passed; `test_h3_pipeline.py` 79 passed, 3 skipped.
- Skip reasons are listed by `-rs` at the end of `R1/tests.txt` (for example the Ascend NPU build, `RL_KERNEL_H3_VAE_DIR` not set, a missing `sglang` kernel module, "needs 8 GPUs").

## R2
Not run yet.
