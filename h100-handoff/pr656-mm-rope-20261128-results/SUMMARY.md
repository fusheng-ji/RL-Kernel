# H100 results: #656 MM-RoPE (`h3_mm_rope_3axis_partial`) on Hopper (handoff pr656-mm-rope-20261128)

Code: head `57c8127c` (#656, the parent of handoff head `ac65f0a7c`, which was checked with `git ls-remote`) and base `test-h3` `60c6aaf9`. Each is a detached worktree with its own strict build (`RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace`, `build-{head,base}.log`, `build_exit=0` for both). `git status --porcelain --untracked-files=no` is empty before and after for both trees (`status-{before,after}-{head,base}.txt`).

Environment (`R1/env.txt`, `R2/env.txt`): torch **2.13.0+cu130**, triton 3.7.1, NVIDIA H100, 2 devices visible. The `_C.__file__` of each run lies inside that run's own worktree. The build info reads `profile: h3-cuda-strict-v1` (CUDA compiler 13.0.88, `fast_math`/`fmad`/`ftz` false). The block-0 weights come from the earlier H3 rounds (`RL_KERNEL_H3_WEIGHTS`), and the Diffusers provider is at `f53d5520` on `PYTHONPATH`.

Hardware: one H100 node. The whole round ran in one Slurm step that held all 4 GPUs of the node, so no other GPU task shared it. R1 and R2 used GPUs 0 and 1; R3 used GPU 0. `nvidia-smi` was recorded at the start and before each task. Before R3, all 4 GPUs showed 0 MiB used and no compute process (`R3/idle-check.txt`). Times (UTC, 2026-11-28): builds 18:06–18:19, R1 18:19–18:39, R2 18:39–19:01, R3 19:01.

| Task | Result | vs README Expected |
|---|---|---|
| R1 head (PR tests + shared set) | **2 failed, 2571 passed, 146 skipped, 1 error** (`R1/tests.txt`) | the head fails nothing that passes on the base |
| R2 base (shared set) | **2 failed, 2462 passed, 146 skipped, 1 error** (`R2/tests.txt`) | the same 2 failures and the same error as R1 |
| R3 head benchmark | **Model-boundary acceptance passed in 16 / 16**; unrounded FP32 diagnostic outliers: forward 0, backward 0 in every case (`R3/bench.log`, `R3/bench/report.md`, `R3/bench/results.json`) | as expected |

## R1 / R2 failures (the same on head and base)

- `tests/models/minimax_h3/test_h3_qwen3vl_layer50.py::test_restore_vision_rope_changes_nothing_without_the_patch`: FAILED, `AttributeError: 'Qwen3VLVisionConfig' object has no attribute 'rope_parameters'`.
- `tests/models/minimax_h3/test_h3_qwen3vl_layer50.py::test_loader_restores_vision_rope_under_sglang_patch[simulated]`: ERROR at setup, the same `AttributeError`. The `[sglang]` variant is skipped.
- `tests/validation/operators/test_ws1_candidate_evidence.py::test_ws1_cuda_and_triton_candidate_runtime_provenance`: FAILED, `AssertionError: error: strict RL-Kernel SM90 GEMM was requested, but the extension was built without KERNEL_ALIGN_DET_GEMM_SM90=1; refusing naive fallback`. The README's build line does not set `KERNEL_ALIGN_DET_GEMM_SM90`.

Compared with B200, which had the same 3 failures on both trees:
- `test_ws1_candidate_evidence.py::test_ws1_cuda_and_triton_candidate_runtime_provenance` fails on H100 too.
- `test_h3_token_refiner.py::test_nodes_accuracy_repeat_batch_and_isolated[1-257]` and `test_h3_projection_runner.py::test_cpu_refusal_preserves_provenance` **pass** on H100, on head and base.
- The two `test_h3_qwen3vl_layer50.py` items above fail on H100 and were not in the B200 list.

No test was changed and nothing was rerun. The failing runs are the results themselves (`R1/`, `R2/`), so there is no separate `not-green-attempts/`.

## R1 checks named in the README

- `test_h3_mm_rope.py` 87 passed, `test_h3_mm_rope_benchmark.py` 14 passed, `test_h3_operator_trace.py` 32 passed.
- `test_block_forward[tiny]`, `test_block_forward[small]` and `test_block_backward` passed. These failed at `norm1` on A40.
- `test_h3_one_block.py`: **27 passed, 0 skipped**. The SM90 GEMM rows run on H100; B200 had 26 passed and 1 skipped. On the base, `test_h3_one_block.py` has 21 tests, all passed.
- Skips: 146 on each tree, the same set (B200: 150). Per file on the head: `test_h3_ring_attention.py` 11, `test_h3_qwen3vl_layer50.py` 11, `test_rope.py` 5, `test_h3_parallel_model.py` 5, `test_h3_audio_vae.py` 4, `test_h3_sglang_rollout.py` 3, `test_h3_packed_layout.py` 3, `test_h3_full_chain.py` 3, `test_h3_parallel.py` 2, `test_h3_packed_io.py` 2, `test_h3_checkpoint_mapper_vllm.py` 2, `test_h3_visual_vae.py` 1. The reasons are in the `-rfs` summary of each `tests.txt`.

## R3 benchmark, forward + backward

Provider / Triton, µs; the B200 reference is from the README.

| Case | H100 | B200 |
|---|---|---|
| bf16 1×264×14×128 | 606.1 / 431.7 | 718.2 / 617.7 |
| bf16 1×73426×14×128 | 4449.4 / 1655.3 | 3858.6 / 1164.5 |
| bf16 1×73426×56×128 | 17393.0 / 6312.3 | 14852.0 / 4335.8 |

All 16 cases, with forward, backward and native timings, are in `R3/bench/report.md`. B200 had one unrounded forward outlier at BF16 `[1,73426,56,128]`; H100 has none.

## Files

`R1/` and `R2/` (`env.txt`, `tests.txt`, `nvidia-smi.txt`, `times.txt`), `R3/` (`bench.log`, `bench/report.md`, `bench/results.json`, `nvidia-smi.txt`, `idle-check.txt`), `build-{head,base}.log`, `status-{before,after}-{head,base}.txt`, `nvidia-smi-start.txt`, `srun.log`. User, paths, environment name, node and PCI ids are redacted (`<HOME>`, `<WORK>`, `<ENV>`, `<E>`, `<PCI>`).
