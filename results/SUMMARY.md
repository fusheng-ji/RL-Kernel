# H100 results: follow-up commits of #747, #749, #751 (handoff `0b6a1c7ad`), 2026-12-17

2 x NVIDIA H100 (driver 580.178.04) on one node (node-a), peer access between them. Env: torch 2.13.0+cu130, Triton 3.7.1, vLLM 0.30.0,
flashinfer 0.6.18.post1 (`env.txt`); `PYTHONNOUSERSITE=1`; nothing installed. Trees: `base` e9d52e95, `base747` ea0528a8, `pr747` fa3dfafb,
`pr749` f7cd02f4, `pr751` 7ae90772, one clean detached worktree each, clean before and after. PR heads checked with `git ls-remote` (no `gh`):
`fix/registry-cuda-rmsnorm-main` fa3dfafb, `fix/nvrtc-cuda13-lookup` f7cd02f4, `fix/vllm-sort-topk-topp-contract` 7ae90772, all unchanged.
`pr749` / `pr751` do not differ from e9d52e95 in `csrc` / `setup.py`; `pr747` differs from ea0528a8 only in `csrc/cuda/norm/rmsnorm.cu`.

| Step | Expected | Happened | Counts |
|---|---|---|---|
| A builds | 3 sm90 builds, every `_C` inside its own tree | `base`, `base747`, `pr747` rc 0 (flags as the README); `pr749` / `pr751` use the `base` `_C`; all five `_C` paths inside their trees, no status lines | 3 / 3 rc 0 |
| B peer probe | no guard: illegal access, unequal values or kernels on `[0]`; guard: peer True, values equal True, devices `[1]` | no guard (`base747`): `CUDA error: an illegal memory access was encountered`, rc 1. Guard (`pr747`): `can_device_access_peer(0,1): True`, `values equal: True`, `rmsnorm kernel devices: [1]`, rc 0 | - |
| C #747 tests | `pr747`: no failures, device test passes; no-guard copy: device test fails | `pr747`: 74 passed, 72 skipped (ROCm / Ascend only), 0 failed, `test_cuda_rms_norm_launches_on_the_input_device` passed. No-guard copy (`ea0528a8` `_C`): 1 failed (illegal memory access), 123 deselected | 74 / 0 / 72; 0 / 1 / 0 |
| D #749 NVRTC | `torch cuda 13.0`, first candidate and loaded `libnvrtc.so.13`; 18 passed, 1 skipped | `torch cuda 13.0`; candidates `libnvrtc.so.13, libnvrtc.so.13, libnvrtc.so.12, libnvrtc.so`; loaded `libnvrtc.so.13`; 18 passed, 1 skipped ("two accelerators required") | 18 / 0 / 1 |
| E #751 sort contract | targeted 10 passed; diff "fixed" = 3 renamed ids, "new" empty | targeted: 10 passed (31 deselected). Dirs: `base` 6 failed, 96 passed; `pr751` 3 failed, 107 passed. `diff.txt`: fixed = `test_captured_full_support_matches_independent_policy[1|4|64]`, new = empty. Both trees fail the 3 `test_strided_linear_forward_backward_matches_contiguous[1|4|64]`, as on B200 | 10 / 0 / 0; base 96 / 6; pr751 107 / 3 |

Deviations: `core.fileMode=false` given per git command (`git -c`), not written to the shared repository config; step timeouts added
(none was reached). Build logs not included (no build failed). No rerun, no code change.
