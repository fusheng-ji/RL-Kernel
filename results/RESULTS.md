# H100 results: RFC #954 row 14 strict D256 attention core (handoff `fc6a89d9d`, code `f2e549681`), 2026-12-17

One NVIDIA H100 (capability (9, 0)) on node-a, 32 cores, step memory cap 256 GB, `MAX_JOBS=32`; README `run.sh` unchanged, about 8 min
wall. Environment: torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0 toolkit, `ninja` on `PATH`, `LD_LIBRARY_PATH` unset. No rerun.
Not pushed by this host (local commit only, as instructed by the coordinator).

| Step | Result |
|---|---|
| S0 | `build rc=0`; capability (9, 0); `_C` inside `<RLK>`; `deterministic_attention_d256_forward` / `_backward` True; `tree-before.txt` and `tree-after.txt` empty |
| S1 | **58 passed, 0 skipped, 0 failed** (40.9 s) |
| S2 | rc 0; both `bitwise:` lines True at 8192 and 32768 (below) |
| S3 | **998 passed, 182 skipped, 4 failed** (89.3 s), rc 1 |

S3 failures (first line of each):
- `tests/runtime/test_attention_dispatch.py::test_registered_backend_resolves_with_provenance`: `assert True is False` (listed in the README, fails on B200 too)
- `tests/runtime/test_attention_dispatch.py::test_implementation_kind_policy_filters_without_marking_fallback` (listed in the README)
- **Not listed:** `tests/ops/attention/test_attention_preprocess.py::test_h100_preprocessor_executes_cuda_qk_norm_and_zigzag_rope`:
  `ModuleNotFoundError: No module named 'transformer_engine'`, then `TransformerEngineRMSNormUnavailable: Transformer Engine RMSNorm forward/backward is unavailable`
- **Not listed:** `tests/ops/attention/test_attention_preprocess.py::test_h100_preprocessor_is_bitwise_batch_invariant_for_2d_positions`: same two lines.
  Both are H100-only tests (skipped on B200) that need Transformer Engine, which this environment does not have; nothing was installed.

measure.txt:

```
== accuracy, 200 tokens, unit-normal inputs
cuda: fwd vs fp64 max abs 8.430e-07 (max |ref| 3.562); vs fp32 spec 3.576e-07
   dQ max abs err 7.496e-03 / max |golden| 2.695e+00
   dK max abs err 1.557e-02 / max |golden| 6.394e+00
   dV max abs err 3.100e-02 / max |golden| 1.076e+01
triton: fwd vs fp64 max abs 8.133e-07 (max |ref| 3.562); vs fp32 spec 4.768e-07
   dQ max abs err 7.496e-03 / max |golden| 2.695e+00
   dK max abs err 1.557e-02 / max |golden| 6.394e+00
   dV max abs err 3.100e-02 / max |golden| 1.076e+01
cuda vs triton: fwd fp32 max abs 4.768e-07, bf16 outputs equal 0.999874
   dQ bf16 equal 0.999858
   dK bf16 equal 0.999834
   dV bf16 equal 0.999829
== latency ms (best of 3) / peak MiB above inputs, one request, Q24 KV4 D256
L=8192 bitwise: tail8==prefill True, decode==prefill True
L=8192 cuda: prefill 133.3, decode(1 tok) 2.09, fwd+bwd 484.7; peak fwd 99, fwd+bwd 355
L=8192 triton: prefill 2135.7, decode(1 tok) 7.69, fwd+bwd 23031.8; peak fwd 99, fwd+bwd 355
L=8192 torch SDPA (native): prefill 1.3, fwd+bwd 6.9; peak fwd 96, fwd+bwd 738
L=32768 bitwise: tail8==prefill True, decode==prefill True
L=32768 cuda: prefill 2100.4, decode(1 tok) 7.99, fwd+bwd 7653.8; peak fwd 396, fwd+bwd 1421
L=32768 torch SDPA (native): prefill 19.0, fwd+bwd 114.3; peak fwd 384, fwd+bwd 2951
```

B200 for context: CUDA 8192: 120 / 1.8 / 433 ms; 32768: 1893 / 7.8 / 6846 ms; Triton 8192: 1922 / 6.2 / 21516 ms.
