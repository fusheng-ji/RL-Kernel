# H100: RFC #954 row 12, per-head Q/K RMSNorm at D256 (2026-12-15)

One H100 (node-b, one GPU, 0 MiB in use at start), torch 2.13.0+cu130, Triton 3.7.1, CUDA 13.0, capability (9, 0).
`<RLK>` = `ee95357439ef65a6867ff69b1a203e8f93f7affb` (handoff `73ae8e588`), the handoff's `run.sh` unchanged
(`KERNEL_ALIGN_FORCE_SM90=1`, `MAX_JOBS=32`), step memory cap 256 GB. No rerun.

| Step | Result | As expected |
|---|---|---|
| S0 build + environment | `build rc=0`; capability (9, 0); `_C` inside `<RLK>`; `rmsnorm_forward`, `rmsnorm_backward_dx`, `rmsnorm_backward_dw`, `rmsnorm_backward_dw_fused`, `rope_apply_sm90` all True; `tree-before.txt` and `tree-after.txt` empty | yes |
| S1 row 12 file (44 tests) | **44 passed, 0 skipped, 0 failed** (12.90 s), including the 2 Hopper-only tests | yes |
| S2 preprocess + `tests/ops/norm` (194 tests) | **111 passed, 73 skipped, 10 failed** (22.26 s) | no: 3 findings (below) |

**S2 failures.** The 7 known `libnvrtc.so.12` failures in `tests/ops/norm/test_reproducible_norm.py` repeated
(`OSError: libnvrtc.so.12: cannot open shared object file: No such file or directory`):
`test_accelerator_bins_preserve_exact_sum_under_repartition` and
`test_accelerator_warp_bins_with_mixed_exponents_and_nonfinite[1|31|32|33|257|32771]`.

**Findings (3 failures not in the expected list):**

| Test | First line |
|---|---|
| `tests/ops/attention/test_attention_preprocess.py::test_h100_preprocessor_executes_cuda_qk_norm_and_zigzag_rope` | `ModuleNotFoundError: No module named 'transformer_engine'` (then `TransformerEngineRMSNormUnavailable: Transformer Engine RMSNorm forward/backward ...`) |
| `tests/ops/attention/test_attention_preprocess.py::test_h100_preprocessor_is_bitwise_batch_invariant_for_2d_positions` | `ModuleNotFoundError: No module named 'transformer_engine'` (then `TransformerEngineRMSNormUnavailable ...`) |
| `tests/ops/norm/test_rms_norm.py::test_registry_dispatches_rms_norm` | `assert False` where `isinstance(<NativeRMSNormOp>, RMSNormCudaOp)` is False: the registry returned the native op, as on B200 (expected to pass on H100; it did not) |

The two preprocessor failures come from the environment: the H100 RL-Kernel environment of the earlier rounds has no
`transformer_engine` package, and these tests need its RMSNorm. Nothing was installed (handoff rule).

**Skips, all in the expected list:** 72 `rmsnorm_ascend kernel not compiled`, 1 `two accelerators required` (73).

**`-s` report lines, S1:**
    [qknorm-vs-fp64] cuda heads=24 zero_centered=True err=2.225e-03
    [qknorm-vs-fp64] cuda heads=4 zero_centered=True err=2.895e-03
    [qknorm-vs-fp64] triton heads=24 zero_centered=True err=2.225e-03
    [qknorm-vs-fp64] triton heads=4 zero_centered=True err=2.895e-03
    [qknorm-vs-fp64] cuda heads=24 zero_centered=False err=2.589e-03
    [qknorm-vs-fp64] cuda heads=4 zero_centered=False err=3.153e-03
    [qknorm-vs-fp64] triton heads=24 zero_centered=False err=2.589e-03
    [qknorm-vs-fp64] triton heads=4 zero_centered=False err=3.153e-03
    [qknorm-cuda-vs-triton] zero_centered=True bits_equal=0.999998 rel=2.37e-04
    [qknorm-cuda-vs-triton] zero_centered=False bits_equal=0.999999 rel=1.43e-04
    [qknorm-bwd-vs-fp64] cuda zero_centered=True dx=1.988e-03 dw=2.513e-03
    [qknorm-bwd-vs-fp64] triton zero_centered=True dx=1.988e-03 dw=2.513e-03
    [qknorm-bwd-vs-fp64] cuda zero_centered=False dx=2.561e-03 dw=2.513e-03
    [qknorm-bwd-vs-fp64] triton zero_centered=False dx=2.561e-03 dw=2.513e-03
