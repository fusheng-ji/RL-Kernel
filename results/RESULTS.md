# #872 T25 P4m: strict MoE layer in Megatron-core MoELayer on H100 (handoff `528915f85`, attempt 2)

One node (8q node-a), 1 H100, 2026-12-10 CET: M0-M3a 00:30-00:33 in one container step (Miles INK-56 image `miles-inkling2-mini.sqsh`), M3b 00:33 in the P4 vLLM env (1 GPU). `<RLK>` = a fresh `git clone` of the branch at `528915f85`, nothing built. Attempt 1 (00:19-00:22) is in `not-green/attempt1/` with `REASON.txt`: its `<RLK>` was a `git worktree` whose git directory the container did not mount, so the identity lines were empty; same code, image and commands.

`exits.txt`:

```
M0 exit=1
M1 exit=0
M2 exit=1
M3a exit=0
M3b exit=0
```

## M0

`env.txt` (the GPU line's UUID-free fields only):

```
HEAD 528915f855751cbb0381adb54b813acec4f42402
HEAD:rl_engine 697d1c9e927960a9b1d4ae7a4c394bdceda1086a
HEAD:tests 542116b6a5b0c7d6bd0b658b814feae1f0b0311f
HEAD:scripts 160635023ba64472a850fa1dd392874631559593
status []
dry_run=unset
2.14.1+cu130 13.0 0.19.0+8e43d3852 2.17.0+miles NVIDIA H100 1
```

`tests.txt`: 1 failed, 52 passed, 1 skipped in 13.95s (expected 53 passed, 1 skipped).
- skipped: `tests/backends/cuda/test_strict_moe.py:238` (no vLLM in the image), as expected.
- failed: `tests/backends/cuda/test_strict_moe.py::test_layer_rows_do_not_depend_on_the_batch`, assertion `_same(batch.router_logits[1000:], alone.router_logits)`; `topk_ids` equal. The same test failed the same way in P4's T0 (results `24005a74f`); a known issue, recorded as it is. Per the README fallback, M1-M3b ran.

## M1 (real Megatron `MoELayer`, contract env)

`pass` true; torch `2.14.1+cu130`, Megatron-core `0.19.0+8e43d3852`; `provenance`: `{"activation": "swiglu.fp32", "backend": "rlkernel.moe_strict.v1", "combine": "contracts.moe_hybrid.reference_combine", "expert_gemm": "rlkernel.moe_grouped_gemm.torch_grouped_mm.v1", "route": "contracts.moe_hybrid.reference_route", "router_contract": "sm90_cublaslt", "router_projection": "fp32_mm.cublaslt_contract"}`

| experts | `bound_ok` | `shared_ok` | `grads_run_to_run` | `native_close` | `recompute_ok` | `replay_ok` | `row_invariant` | `native` rows_same_route / rows | max_abs_same_route |
|---|---|---|---|---|---|---|---|---|---|
| `TEGroupedMLP` | true | true | true | true | true | true | true | 128 / 128 | 0.00048828125 |
| `SequentialMLP` | true | true | true | true | true | true | true | 128 / 128 | 0.00048828125 |

B200 dry run: 128 rows, max_abs 4.9e-4 / 6.1e-4.

## M2 (no contract env: must refuse)

`M2 exit=1`; `pass` false; `error`: `RuntimeError('strict MoE router projection requires CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 before the process starts')`

## M3 (strict-layer digests)

- M3a (Miles image): torch `2.14.1+cu130`, CUDA `13.0` (`M0/env.txt`).
- M3b (P4 vLLM env): `2.10.0+cu129 12.9 0.19.1` (torch, CUDA, vLLM).
- `compare`: `equal` 1 tokens 8/8, 7 tokens 8/8, 64 tokens 8/8, 256 tokens 8/8, 1024 tokens 8/8; `differs` `{}`. 8/8 at every token count: rollout in the P4 env and training in the Miles image give the same strict MoE bits.

## Notes

- `<OUT>/tmp` and `<OUT>/triton` left out (README). No `.pt` in this folder.
- `<RLK>` clean before and after (`status-before.txt`, `status-after.txt`).
