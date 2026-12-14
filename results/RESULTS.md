# RFC #954 row 22 (gated RMSNorm) on one H100: results

Handoff `83b3da847`, pin `bf322ba19` (clean worktree, `git worktree add --detach`), `run.sh <RLK> <OUT>` as written,
one H100 (capability 9.0) of node-a, 12-14 04:31-04:35 CET. Environment: torch 2.13.0+cu130, Triton 3.7.1,
`CUDA_HOME` = CUDA 13.0 toolkit (nvcc 13.0.88, matches torch's cu130), ninja on `PATH`, `LD_LIBRARY_PATH` empty
(0 libcudart files on it); GPU idle at the start (0 MiB used). See `launch.txt`.

| step | result | passed | skipped | failed | deselected |
|---|---|---|---|---|---|
| S0 build + env | `build rc=0`, capability `(9, 0)`, all 5 `_C` symbols True, tree clean before and after | - | - | - | - |
| S1 row 22 tests | green | 24 | 0 | 0 | - |
| S2 norm + VJP tests | **not green** | 107 | 73 | **7** | 25 |

Expected S2 on H100: 114 passed, 73 skipped, 25 deselected. The skips are the 73 listed in the README
(72 `rmsnorm_ascend kernel not compiled`, 1 `two accelerators required`); no other skip.

## S2 failures (first line of each)

All 7 are in `tests/ops/norm/test_reproducible_norm.py`, outside the row 22 change (the pin's 8 changed files do
not touch `rl_engine/ops/norm/reproducible.py` or this test file):

- `test_accelerator_bins_preserve_exact_sum_under_repartition`
- `test_accelerator_warp_bins_with_mixed_exponents_and_nonfinite[1]`, `[31]`, `[32]`, `[33]`, `[257]`, `[32771]`

Each one: `E   OSError: libnvrtc.so.12: cannot open shared object file: No such file or directory`, raised at
`rl_engine/ops/norm/reproducible.py:80` (`_kernel`), which loads NVRTC by
`glob(<torch>/../nvidia/cuda_nvrtc/lib/libnvrtc.so*)` and otherwise falls back to `libnvrtc.so.12`. In this
torch 2.13.0+cu130 environment NVRTC ships as `nvidia/cu13/lib/libnvrtc.so.13` (no `nvidia/cuda_nvrtc/`), so
the glob finds nothing and the CUDA 12 fallback name does not exist. Reported as found: nothing changed, no rerun,
no `-x -s` rerun.

## `-s` report lines

```
[gated-norm-vs-fp64] cuda torch.float32 max_rel_err=1.293e-07
[gated-norm-vs-fp64] cuda torch.bfloat16 max_rel_err=2.012e-03
[gated-norm-vs-fp64] triton torch.float32 max_rel_err=1.293e-07
[gated-norm-vs-fp64] triton torch.bfloat16 max_rel_err=2.012e-03
[gated-norm-vs-hf-cast] bf16 elements_differing=0.3490
[gated-norm-cuda-vs-triton] fp32 bits_equal=0.5575 max_rel=1.07e-07
[gated-norm-bwd-vs-fp64] cuda torch.float32 dx=1.37e-07 dw=5.51e-07 dgate=2.58e-07
[gated-norm-bwd-vs-fp64] cuda torch.bfloat16 dx=2.32e-03 dw=2.08e-03 dgate=1.97e-03
[gated-norm-bwd-vs-fp64] triton torch.float32 dx=1.37e-07 dw=5.51e-07 dgate=2.58e-07
[gated-norm-bwd-vs-fp64] triton torch.bfloat16 dx=2.32e-03 dw=2.08e-03 dgate=1.97e-03
```

B200 reference: S1 9 s, S2 11 s; forward vs FP64 1.3e-7 (FP32) / 2.0e-3 (BF16); backward 1.4e-7 to 5.5e-7 (FP32);
CUDA vs Triton FP32 bits equal 55.8 %, max rel 1.1e-7. H100: S1 8.6 s, S2 14.8 s.
