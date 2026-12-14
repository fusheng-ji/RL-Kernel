# NVRTC cu13 lookup fix on H100: results

`tests/ops/norm/test_reproducible_norm.py` on one H100, torch 2.13.0+cu130 (NVRTC ships as `nvidia/cu13/lib/libnvrtc.so.13`,
there is no `nvidia/cuda_nvrtc/`), Triton 3.7.1. Details in `launch.txt`.

| tree | commit | passed | skipped | failed | time |
|---|---|---:|---:|---:|---:|
| A (main) | `9859b4db0` | 7 | 1 | **7** | 3.30 s |
| B (fix) | `f4fd66a2c` | 14 | 1 | 0 | 3.38 s |

The skip in both trees is `two accelerators required` (one GPU visible).

## A: failures (first line of each)

All 7 raise `OSError: libnvrtc.so.12: cannot open shared object file: No such file or directory` at
`rl_engine/ops/norm/reproducible.py` (`_kernel`, NVRTC load), the same 7 as in RFC #954 row 22 S2:

- `test_accelerator_bins_preserve_exact_sum_under_repartition`
- `test_accelerator_warp_bins_with_mixed_exponents_and_nonfinite[1]`, `[31]`, `[32]`, `[33]`, `[257]`, `[32771]`

## B

The same 7 tests pass with the fix; no failure. The fix makes the difference on H100 with this cu130 environment.
