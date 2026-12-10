# #872 T25 router fix on H100 (handoff `0661f451c`): all gates pass

One node (node-a), 1 H100, 2026-12-10 CET: H1 06:17-06:21 in the P4 vLLM env (areal bundle, vLLM 0.19.1), H2 06:21-06:24 in the
Miles image (`miles-inkling2-mini.sqsh`, the README's container step). `<RLK1>` and `<RLK2>` are fresh clones of the branch at
`0661f451c` (`rlk.txt`), nothing built, clean before and after (`status []` and `status after []` in both `env.txt`). Steps named
`exp`, 1 GPU each, `stage.sh` as in the README.

**Verdict:** every gate below passes: the fixed-chunk cuBLASLt router holds on SM90 in both environments, and D is equal at all
five token counts. (Our run driver first recorded this attempt as failed because it expected every exit to be 0; by the README,
H2 `M2 exit=1` is the expected refusal. Corrected 2026-12-10 ~12:00 CET; nothing was rerun.)

## Deviation: H1 ran 85 tests, not 47

H1 env has megatron; T0 ran the full set; M1/M2 ran there too, same verdicts.

`stage.sh` adds `tests/integrations/engines/train/megatron/test_megatron_strict_moe.py` to T0 and runs M1 / M2 whenever
`env.txt` has a `megatron` line. The P4 vLLM env has Megatron-Core 0.19.0 (`megatron 0.19.0 2.11.0` in H1 `env.txt`), so H1
`tests.txt` reads `84 passed, 1 skipped`, where the README expects `47 passed`, and H1 also has `m1-megatron.*` and
`m2-no-contract.*`. H1 and H2 then run the same 85 tests; each skips a different one:

| stage | tests.txt | the one skip (`-rs` line, verbatim) |
|---|---|---|
| H1 | `84 passed, 1 skipped, 2 warnings in 51.47s` | `SKIPPED [1] tests/integrations/engines/train/megatron/test_megatron_strict_moe.py:428: could not import 'miles.utils.replay_base': No module named 'miles'` |
| H2 | `84 passed, 1 skipped, 2 warnings in 27.36s` | `SKIPPED [1] tests/backends/cuda/test_strict_moe.py:240: could not import 'vllm.model_executor.models.qwen3_moe': No module named 'vllm'` |

H1's skip is `test_real_miles_manager` (the Miles routing-replay manager; there is no Miles in the vLLM env). No test is skipped
for "router contract is SM90" in either stage.

### vLLM tests in H1

`pytest -q` prints no test names, so the list below comes from the test file at `0661f451c` and H1's counts: 85 collected,
84 passed, 0 failed, and the only skip is the Miles test above. The vLLM binding block of `tests/backends/cuda/test_strict_moe.py`
starts with a module-level `pytest.importorskip("rl_engine.integrations.engines.rollout.vllm.moe")` (line 149); had it skipped,
the whole module would show as skipped. Every vLLM test therefore ran and passed in H1:

| test (`tests/backends/cuda/test_strict_moe.py`) | H1 | H2 |
|---|---|---|
| `test_binding_runs_the_shared_layer` | passed | passed |
| `test_binding_refuses_unsupported_topologies` (5 cases: tp_size, ep_size, sequence-parallel, EPLB, shared expert) | passed (5) | passed (5) |
| `test_binding_refuses_rewritten_weight_layouts` | passed | passed |
| `test_binding_refuses_wrong_shapes` | passed | passed |
| `test_patch_and_unpatch_qwen3_moe_block` (the vLLM patch test, needs `vllm.model_executor.models.qwen3_moe`) | **passed** | skipped (no vLLM) |

## Gates

### H1 (P4 vLLM env)

`env.txt`:

```
HEAD 0661f451c2ab89fd01f983bc3bc41ce65b11c459
HEAD:rl_engine c3056b0141ec332e0b17fc51e4274eba0b686942
HEAD:tests f13d31cb36617a0dc31c041f8608a77ffd85720a
HEAD:scripts c7dedb586764e241e39c815d2d262e6aff1dc0df
status []
2.10.0+cu129 12.9 3.6.0 NVIDIA H100 1
vllm 0.19.1
megatron 0.19.0 2.11.0
status after []
```

`exits.txt`:

```
T0 exit=0
D exit=0
P1 exit=0
P2 exit=0
M1 exit=0
M2 exit=1
```

### H2 (Miles image)

`env.txt`:

```
HEAD 0661f451c2ab89fd01f983bc3bc41ce65b11c459
HEAD:rl_engine c3056b0141ec332e0b17fc51e4274eba0b686942
HEAD:tests f13d31cb36617a0dc31c041f8608a77ffd85720a
HEAD:scripts c7dedb586764e241e39c815d2d262e6aff1dc0df
status []
2.14.1+cu130 13.0 3.8.0 NVIDIA H100 1
megatron 0.19.0+8e43d3852 2.17.0+miles
miles replay_base
status after []
```

`exits.txt`:

```
T0 exit=0
D exit=0
M1 exit=0
M2 exit=1
```

| gate | H1 | H2 |
|---|---|---|
| `env.txt` tree ids, `status []`, `status after []`, H100 | true | true |
| version lines (H1 `vllm`; H2 `megatron`, `miles replay_base`) | true | true |
| tests (H1 README 47 passed: see the deviation; H2 84 passed, 1 skipped = the vLLM patch test) | 84 passed, 1 skipped (Miles) | true |
| exits (T0, D 0; H1 P1, P2 0; H2 M1 0, M2 1) | true (+ M1 0, M2 1) | true |
| H1 `p1-eager.json` pass, every layer bitwise, `sm90_cublaslt_fixed_chunk` | true | - |
| H2 `m1-megatron.json` pass, all checks true for both expert classes and in `miles`, `sm90_cublaslt_fixed_chunk` | (H1 M1 also pass, no `miles`) | true |
| H2 `m2-no-contract.log` names `CUBLAS_WORKSPACE_CONFIG` | (H1 M2 too) | true |
| H2 `digest.json` `compare`: equal at all five token counts | - | true |

## H1 P1 (eager)

`pass: true`, `bound_ok: true`, `generated_ok: true`, `recompute_ok: true`, `hooked_blocks: [2]`.

| layer (`training_recompute`) | calls | bitwise | max_abs |
|---|---|---|---|
| model.layers.0.mlp | 16 | true | 0.0 |
| model.layers.1.mlp | 16 | true | 0.0 |

`provenance`:

```json
{"activation": "swiglu.fp32", "backend": "rlkernel.moe_strict.v1", "bound_layers": 2, "combine": "contracts.moe_hybrid.reference_combine", "expert_gemm": "rlkernel.moe_grouped_gemm.torch_grouped_mm.v1", "fallback": false, "interface": "vllm.model_executor.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward", "operator": "rlkernel.moe_strict.v1", "route": "contracts.moe_hybrid.reference_route", "router_contract": "sm90_cublaslt_fixed_chunk", "router_projection": "rlkernel.router_projection.cublaslt_fixed_chunk_fp32.v1", "vllm_moe_backend": "TRITON"}
```

## H1 P2 (compiled, recorded)

`bound_ok: true`, `generated_ok: true`, `pass: true`; 2 of 4 prompts' tokens equal P1's (P4 also had 2 of 4);
`router_contract` `sm90_cublaslt_fixed_chunk`.

## H2 M1 (Megatron `MoELayer`, Miles R3)

`pass: true`. Per expert class (every check true):

| experts | class | bound_ok | row_invariant | recompute_ok | moe_layer_recompute | grads_run_to_run | replay_ok | router_replay_present | shared_ok | native_close | native (max_abs / max_rel, same route rows) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| te_grouped | TEGroupedMLP | true | true | true | true | true | true | true | true | true | 0.000488 / 0.01198, 128 of 128 |
| sequential | SequentialMLP | true | true | true | true | true | true | true | true | true | 0.000488 / 0.01176, 128 of 128 |

`miles`:

| experts | pass | registered | record_ok | replay_forward_ok | replay_backward_ok | native_replay_close (max_abs / max_rel) | checked_calls |
|---|---|---|---|---|---|---|---|
| te_grouped | true | true | true | true | true | true (0.000488 / 0.00966) | 2 |
| sequential | true | true | true | true | true | true (0.000977 / 0.01282) | 2 |

`provenance`:

```json
{"activation": "swiglu.fp32", "backend": "rlkernel.moe_strict.v1", "combine": "contracts.moe_hybrid.reference_combine", "expert_gemm": "rlkernel.moe_grouped_gemm.torch_grouped_mm.v1", "route": "contracts.moe_hybrid.reference_route", "router_contract": "sm90_cublaslt_fixed_chunk", "router_projection": "rlkernel.router_projection.cublaslt_fixed_chunk_fp32.v1"}
```

H1 M1 (recorded, not gated): `pass: true`, both expert classes all checks true, native 128 of 128 rows same route; `miles` null
(no Miles in the vLLM env).

## H2 M2 (no contract env)

```
RuntimeError('strict MoE router projection requires CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 before the process starts')
```

H1 M2: the same error line.

## H2 digest compare

```json
{"differs": {}, "equal": {"1": 8, "1024": 8, "256": 8, "64": 8, "7": 8}, "of": 8, "other": "digest.json"}
```

## Launch

- H1: the P4 vLLM env activated by its bundle scripts (`cluster_env.sh`, `activate.sh`), not by `env PATH=$(dirname <PY>):$PATH`;
  the same env P4 ran in.
- H2: the README's container flags; mounts `<RLK2>` and `<OUT>` only. `<RLK2>` is a clone, not a worktree, so `<REPO>` is not
  needed for the identity lines (both present in `env.txt`).
- Both steps on one node of a 2-node job, `--gres=gpu:1`, the other three GPUs unused by this run.
