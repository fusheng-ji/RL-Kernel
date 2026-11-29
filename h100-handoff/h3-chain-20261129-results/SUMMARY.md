# H100 results: the H3 merge chain (#656 → #663 → #876 → #871 → #874 → #875) on Hopper (handoff h3-chain-20261129)

Code: the chain tip `5986ccc7c8aebe34fb368d696ae13678c5b2304d` (#875's head, the parent of handoff head `1a8b018e8`, checked with `git ls-remote`) and the base `test-h3` `60c6aaf94b95976ad45ca9b30da8d0544d72d442`. Each is a detached worktree with its own strict build (`RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32`, `C1/build.log` and `C2/build.log`, both `build_exit=0`).
- Environment: torch 2.13.0+cu130 and triton 3.7.1 (the env of the earlier H3 pipeline rounds), 4 × NVIDIA H100.
- Build info: `profile: h3-cuda-strict-v1`, and `_C.__file__` inside each run's own worktree (`C1/env.txt`, `C2/env.txt`).
- `git status --porcelain --untracked-files=no` is empty before and after for both trees.
- Block-0 weights and the H3 checkpoint are those of the pipeline rounds; the Diffusers provider is at `f53d5520`.

Hardware: one 2 × 4 H100 allocation, held only by this account.
- C1 and C2 ran on node-a's 4 GPUs, in one step; node-b ran nothing of ours meanwhile. C3 and C4 ran 8 ranks over both nodes, 4 per node, with rank 0 on node-a.
- Before each task: an exclusivity check (`C12.exclusive.txt`, `C3.exclusive.txt`, `C4.exclusive.txt`) and `nvidia-smi` (`C1/`, `C2/`, `C3/nvidia-smi-node-{a,b}.txt`, `C4/…`).
- No NCCL variable was exported; every inherited `NCCL_*` / `TORCH_NCCL_*` variable was unset first.
- Times (UTC, 2026-11-29): builds 01:42–01:49, C1 01:49–02:27, C2 02:27–02:59, C3 02:59–03:18, C4 03:18–03:32.

| Task | Result | vs README Expected |
|---|---|---|
| C1 chain tip, tests | **2 failed, 2952 passed, 96 skipped, 1 error** (`C1/tests.txt`) | as expected |
| C2 base, tests | **2 failed, 2515 passed, 93 skipped, 1 error** (`C2/tests.txt`) | the same failures and error as C1 |
| C3 model, strict boundaries, 2 × 4 | the three rows bitwise; both controls as noted (`C3/*/report.json`) | as expected |
| C4 G5 under PP, 2 × 4 | both rows pass; the control fails on rank 5 only (`C4/*/report.json`) | as expected |

## C1 vs C2

The same 3 items fail on both trees, and they are the ones the per-PR H100 rounds reported:
- `test_h3_qwen3vl_layer50.py::test_restore_vision_rope_changes_nothing_without_the_patch`: FAILED, `Qwen3VLVisionConfig` has no `rope_parameters` in this transformers.
- `test_h3_qwen3vl_layer50.py::test_loader_restores_vision_rope_under_sglang_patch[simulated]`: ERROR at setup, the same cause.
- `test_ws1_candidate_evidence.py::test_ws1_cuda_and_triton_candidate_runtime_provenance`: FAILED, `strict RL-Kernel SM90 GEMM was requested, but the extension was built without KERNEL_ALIGN_DET_GEMM_SM90=1` (a build flag the README's build line does not set).

**No test that passes on the base fails on the chain.**

Three tests passed on the base and do not exist on the tip. They were **renamed, not removed**, by #663's own commit `34391ba99`, which is in the chain:

| name on the base | name on the tip | C1 result |
|---|---|---|
| `test_packed_forward_is_bitwise_the_providers[text_dtype0]`, `[text_dtype1]` | a `bind_pack` parameter was added, giving 4 cases: `[select_only-text_dtype0]`, `[select_only-text_dtype1]`, `[pack_and_select-text_dtype0]`, `[pack_and_select-text_dtype1]` | 4 PASSED |
| `test_the_full_model_binds_the_cuda_row_and_reports_it` | `test_the_full_model_binds_the_cuda_rows_and_reports_them[pack_and_select]`, `[select_only]` | 2 PASSED |

All 6 renamed IDs pass, so **C1 shows no regression against C2.**

Tests that must pass on the chain (README), all from `C1/tests.txt`:
- `test_h3_mm_rope.py` 87 passed;
- `test_h3_qk_rmsnorm.py` 40 passed;
- `test_h3_one_block.py` **28 passed, 0 skipped**: the SM90 GEMM rows run on H100;
- `test_h3_operator_trace.py` 32 passed;
- `test_h3_packed_forward.py` 22 passed, including `test_stage_parts_run_the_ops_bind_installed[select_only]` and `[pack_and_select]`;
- `test_h3_pipeline.py` 79 passed and 3 skipped (`needs 8 GPUs`);
- `test_h3_grid_actor.py` 73 passed;
- `test_index_select.py` 153 passed.

Every skip reason is in the `-rfs` summary of each `tests.txt`.

## C3: 50-block model, strict boundaries, 8 ranks over two nodes

No `--provider-boundaries`, so `strict_boundaries` is true in every report. Per-rank values are from `ranks[*]`.

| row | `all_bitwise` | first drift forward / backward | `handoffs_verified` | `pp_sizes` | `parallel_peak_bytes` per rank | `resident_param_bytes` per rank | `seconds.parallel` per rank |
|---|---|---|---|---|---|---|---|
| `--pp 2 --tp 4 --size 925 --lora-rank 64 --train-time-embedder` | true | null / null | true on all 8 ranks | [25, 25] | 18.5–20.0 GiB | 16.7–18.2 GiB | 2.8–9.6 s |
| `--pp 4 --tp 2 --size 925 --lora-rank 64 --train-time-embedder` | true | null / null | true on all 8 ranks | [13, 13, 12, 12] | 11.9–14.3 GiB | 10.1–12.5 GiB | 3.5–8.3 s |
| `--pp 8 --tp 1 --size 925` | true | null / null | true on all 8 ranks | [7, 7, 6, 6, 6, 6, 6, 6] | 8.3–11.1 GiB | 7.2–10.0 GiB | 4.4–15.7 s |
| control `--pp 4 --tp 2 --size 40 --inject-handoff 26:5` | false | **`handoff.26` row 5**, stage 2, owner ranks 4–5 / `block.49.grad` row 8 | true on all 8 ranks | [13, 13, 12, 12] | 11.6–14.0 GiB | 10.1–12.5 GiB | 1.5–4.2 s |
| control `--inject-handoff 26:5:wire` | false | the same as the control above | — | [13, 13, 12, 12] | | | |

`nccl_env` is `{"NCCL_RUNTIME_CONNECT": "0"}` in every report, set by the tool itself. The wire control is **refused on all 8 ranks** (`refused`: "forward 1->2 position 0: pass 0 hidden_states at block 26 arrived changed; …"). Loading the checkpoint took 55–80 s per rank.

## C4: G5 under PP, 8 ranks over two nodes

Common flags: `--checkpoint <CKPT> --provider-boundaries --refiner-lora --size 928`.

| row | `summary.pass` | `every_canonical_tensor_is_held` | `export_is_canonical` | failing ranks | `grid_peak_bytes` (rank 0) |
|---|---|---|---|---|---|
| `--pp 4 --tp 2 --repeat --passes 5` | true | true | true on all 8 ranks | none | 14.9 GiB |
| `--pp 2 --tp 4 --repeat` | true | true | true on all 8 ranks | none | 20.5 GiB |
| control `--pp 2 --tp 4 --max-norm 1e9 --inject 30.attn.to_v.A:5` | **false** | true | true on all 8 ranks | **rank 5 only** | 20.5 GiB |

Per rank, the blocks, the refiner and their repeats are bitwise (`summary.ranks[*]`). `nccl_env` is `{"NCCL_RUNTIME_CONNECT": "0"}`.

## Files

`C1/` and `C2/` (`build.log`, `env.txt`, `tests.txt`, `nvidia-smi.txt`, `times.txt`), `C3/` and `C4/` (each row's `.log` and `<row>/report.json`, `rows.txt`, `nvidia-smi-node-{a,b}.txt`), the exclusivity checks, `status-{before,after}-{tip,base}.txt`, and the driver logs (`chain-driver.log`, `c12.srun.log`). There is no `not-green-attempts/`: nothing failed outside the expected items. Redacted: user, paths, environment name, node names (`node-a` / `node-b`), IPs, PCI ids.
