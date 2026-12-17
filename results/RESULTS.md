# H100 results: RFC #420 H3 shared trajectory contract, candidate_strict arm (handoff `468ce8f98`, code `e22b71859`), 2026-12-17

One NVIDIA H100 (capability (9, 0), driver 580.178.04) on node-b, 1 GPU, job name `exp`; README `run.sh` stages build, contract, fresh
unchanged; all rc 0 (build 3.4 min, contract 3.3 min incl. 79 s load, fresh 1.5 min). torch 2.13.0+cu130, Triton 3.7.1; `_C` and `_H3_C` in
tree; provider diffusers `f53d552`; checkpoint `MiniMax-H3@42ed227` (14 shards). Nothing installed. No rerun. Local commit only (not pushed).

**Deviation:** `<OVERLAY>` and `<VLLM_OMNI>` were **new empty placeholder directories** (the earlier overlay and vLLM-Omni `12e92800` were not
found here; the code under test imports neither). `<PY>` has `accelerate` 1.15.0, so this is case 1 of the coordinator's rule (empty
overlay). No `ImportError` occurred.

| Arm | repeat | batched forced | batched free-running | neg_perturb | neg_grid | legacy digests | fresh process | capture s |
|---|---|---|---|---|---|---|---|---|
| provider | pass, 0/120 differ | fail at step 0 velocity.video, 120/120 differ, max state rel-L2 video 1.1e-2 / audio 9.5e-3 | fail at step 0 velocity.video, max state rel-L2 4.6e-2 / 4.4e-2 | fail at step 10 velocity.video | input mismatch: sigma grids differ | all true | sha equal, pass | 3.26 (fresh 2.24) |
| candidate | pass, 0/120 differ | fail at step 0 velocity.video, 120/120 differ, max 1.5e-2 / 1.1e-2 | fail at step 0 velocity.video, max 5.3e-2 / 3.8e-2 | fail at step 10 velocity.video | input mismatch: sigma grids differ | all true | sha equal, pass | 7.60 (fresh 7.54) |
| **candidate_strict** | **pass**, 0/120 differ | **pass**, 0/120 differ | **pass**, 0/120 differ | fail at step 10 velocity.video | input mismatch: sigma grids differ | all true | sha equal, pass | 7.63 (fresh 7.65) |

No `dispatch ... differs from declared` reason anywhere. `not_run` is empty.

`candidate_strict` dispatch witness (`contract/candidate_strict-reference.json`, profile, `strict_boundaries` True): attention
`DeterministicAttentionOp`, attention_h3 `H3FullAttentionOp`, down_gemm `H3FFNDownGemmOp`, gate `H3GateResidualCudaOp`, gate_up_gemm
`H3FFNGateUpGemmOp`, gemm `TritonDetGemmOp`, norm `H3RMSNormCudaOp`, o_gemm `H3AttentionOGemmOp`, projection `H3AdaLNProjectionCudaOp`,
qk_norm `H3QKRMSNormCudaOp`, qkv `H3QKVGemmCudaOp`, rope `TritonH3MMRoPEOp`, swiglu `SwiGLUCudaOp`.

`candidate_vs_provider` (report only): fail, first divergence at step 0 velocity.video, max_abs 1.09, rel-L2 0.176; final state rel-L2
maximum video **0.054**, audio **0.040** (B200: 0.09 / 0.06).

The `.safetensors` files are copied byte for byte (SHA-256 equal before and after the copy).
