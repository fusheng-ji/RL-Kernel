# H100 results: MM-RoPE row in the H3 grid block (handoff `f2333240f`, code `6ff9e7b1f`)

Data only; the conclusions are the owner session's. R1 and R2 are done.

## Setup
- `git ls-remote`: `handoff/h100-h3-grid-rope-20261129` at `f2333240f156dfd3d0fbb9cadef47f1aed5c8310`; `<W>` is a detached worktree at its parent `6ff9e7b1f90e9249ce0f8afb5ca387f597dacf81` (on `e00224286`). `6ff9e7b1f` changes `rl_engine/validation/models/h3_tp.py`, `tests/models/minimax_h3/test_h3_parallel.py` and `docs/operators/h3-parallel.md`.
- `<E>`: the chain round's environment (torch 2.13.0+cu130, triton 3.7.1); `<PROVIDER>`: Diffusers `f53d552036a0d1bd5570782a39cd40cfabf112bc` on `PYTHONPATH`. No NCCL variable exported, nothing installed.
- Build on node-b of `<JOB_4>` (H100, 4 GPUs held by the step; node-a of the same job ran another task of ours, the #635 setup, on its own GPUs): `build_exit=0`; `env.txt`: `profile: h3-cuda-strict-v1`, `_C` inside `<W>`.
- `git status --porcelain --untracked-files=no`: empty before, after R1 and after R2 (`status-before.txt`, `status-after-r1.txt`, `status-after-r2.txt`).

## R1: `pytest -v -p no:cacheprovider -rfs tests/models/minimax_h3 tests/ops/rope` (4 GPUs, 16:35–17:16Z)

`1 failed, 2454 passed, 96 skipped, 23 warnings, 1 error in 2479.40s (0:41:19)` (`R1/tests.txt`).

- The failure and the error are the two the README allows, both in `test_h3_qwen3vl_layer50.py` with `AttributeError: 'Qwen3VLVisionConfig' object has no attribute 'rope_parameters'`:
  - FAILED `test_restore_vision_rope_changes_nothing_without_the_patch`;
  - ERROR (setup) `test_loader_restores_vision_rope_under_sglang_patch[simulated]`.
- `test_h3_parallel.py` 79 passed, including the new `test_grid_block_runs_the_qk_norm_and_rope_rows_it_reports`; `test_h3_mm_rope.py` 87 passed; `test_h3_grid_actor.py` 73 passed; `test_h3_pipeline.py` 79 passed, 3 skipped.
- Skip reasons are listed by `-rs` at the end of `R1/tests.txt` (for example the Ascend NPU build, `RL_KERNEL_H3_VAE_DIR` not set, a missing `sglang` kernel module, "needs 8 GPUs").

## R2: G5, TP4 × CP2 + SP, six rows (8 ranks, 4 per node, ranks contiguous per node; 17:52–18:31Z)

On `<JOB_3>` (node-a / node-b), after the AReaL queue had ended there; only this job on both nodes and no other step (`R2/exclusive.txt`). The same `<W>` and build as R1, no rebuild. No NCCL variable exported (`R2/nccl-env.txt` is empty; every report's `nccl_env` is `{"NCCL_RUNTIME_CONNECT": null}`). `nvidia-smi` at the start: `R2/nvidia-smi-node-{a,b}.txt`.

| row | exit | `pass` | `every_canonical_tensor_is_held` | ranks passing | grid s/step (rank 0, steps 1 / 2) | canonical s/step |
|---|---:|---|---|---|---|---|
| `--cp-mode ring --size 928` | 0 | true | true | 8/8 | 31.69 / 6.50 | 12.06 / 10.68 |
| `--cp-mode ulysses --size 928` | 0 | true | true | 8/8 | 15.81 / 6.55 | 12.19 / 10.89 |
| `--cp-mode ring --size 928 --lora-b-zero` | 0 | true | true | 8/8 | 30.26 / 6.38 | 12.20 / 10.82 |
| `--cp-mode ring --size 928 --max-norm 1e-3` | 0 | true | true | 8/8 | 14.85 / 6.51 | 12.21 / 10.79 |
| control `--max-norm 1e9 --inject 17.attn.to_v.A:2` | 0 | **false** | true | 7/8, **only rank 2 fails** | 6.79 / 6.45 | 12.33 / 10.78 |
| `--cp-mode ring --size recipe` | 0 | true | true | 8/8 | 56.77 / 26.70 | 89.59 / 88.31 |

- Every rank of every row reports `kernels.rope` `rl_engine.backends.shared.triton.rope.h3_mm_rope.TritonH3MMRoPEOp` and `kernels.qk_norm` `rl_engine.backends.cuda.model_specific.minimax_h3.qk_rmsnorm.H3QKRMSNormCudaOp`.
- Control, rank 2, step 0: `block_grads_mismatched` `["17.attn.to_v.A"]` (1 of 674 gradients), norms and losses equal, no tensor mismatch; step 1 has no mismatch.
- Each row's `report.json` is in `R2/<row>/`, its log in `R2/<row>.log`. The `export/` directories (2.6 GB per row, exported tensors) are not committed.
- Harness note (not a result): in the first launch, `srun` inside the row loop read the loop's stdin, which held the row list, so only `ring-928` ran and the loop ended. The runner was fixed (`srun ... < /dev/null`, rows that already ran are skipped) and the other five rows ran at 17:59–18:31Z; `ring-928` was not rerun (`R2/runner-note.txt`).
