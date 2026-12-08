# RL-Align/RL-Kernel#985 (strict vLLM TP arena sized from the engine config): H100 evidence

One H100 node (4 × H100, cc 9.0), torch 2.10.0+cu129, CUDA 12.9, `rl_engine._C` built for sm90 in the tested tree. The tested trees are the #985 head `799e2b9c7` plus a handoff directory and one new test file (`tests/backends/cuda/test_strict_decode_matches_training_gqa.py`). None of the code or tests that #985 changes differ from the PR head. SHAs are in `commit.txt`. Paths, host names and job ids are replaced with placeholders: `<WORK>`, `<HOME>` and `<TREE>` in text files, the same escaped as `&lt;…&gt;` in the JUnit `.xml` files, and `node-a` for the host.

| folder | run | what |
|---|---|---|
| `h100-r2/` | S1-only rerun, tree `e11819bd9`, results `cbdf56fc1` | **S1** `test_canonical_column_fusion.py` (24) + `test_canonical_backward_fusion.py` (54): **78 passed, bitwise** (`torch.equal` on the bf16 bits). Per shard: Qwen3-8B TP4 (4,096 / 3,072) 12, (4,096 / 3,584) 27; Qwen3-32B TP4 (5,120 / 6,400) 39. Run with `CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1` (`stages/S1-ffn-fusion.env`) |
| `h100-r1/` | full run, tree `740137ad0`, results `9d9ce0407` | **S3** `test_deterministic_all_reduce_capacity.py`, 4 GPUs: passed (unsized arena refuses 80 / 160 MiB; sized arena bitwise equal to the fixed-tree sum on all ranks). **S2** strict paged decode vs training forward at GQA ratio 4 (control) and 8: 72 passed (RFC #872 task 24, not part of #985). **S1** did not run: all 78 cases stopped before any comparison because the cuBLASLt startup variables were not set (`S1-NOTE.md`); `h100-r2/` is the rerun |

Each folder has `status.txt`, `SUMMARY.txt` (per stage, per shape group, gates), `build/build-check.txt` (GPU, torch/CUDA, `_C` loaded from the tree, its sha256), `build/build-tail.log`, and `stages/<stage>.{log,xml}`.
