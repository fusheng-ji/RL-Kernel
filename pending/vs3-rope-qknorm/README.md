# Vidu S3 rows 09 + 10 evidence (RFC #1015)

PR head `1bb14554d` (strict tables + fused Q/K norm/RoPE) on `d8abfb818` (pow-mode golden fix) on #1043 (`04ce0d8ac`).

## b200/ (1x NVIDIA B200, torch 2.13.0+cu130, Triton 3.7.1, Triton's bundled ptxas-blackwell)

Measured on a tree whose only difference from `1bb14554d` is `benchmarks/vidu_s3/plot_rope_qknorm.py`
(legend placement and a linear forward-error axis). Kernels, golden, tests and gate scripts are identical.

| File | Content |
|---|---|
| `gate_row10.json` / `.log` | `rope_phase_tables_gate.py --upstream <clone>`: 330/330 pass (241 table, 63 rotation, 26 avatar; 126 of them against the released kernels) |
| `gate_row09.json` / `.log` | `qk_rmsnorm_rope_identity_gate.py --upstream <clone>`: 76/76 pass (36 forward bitwise, 18 of them against the released modules; 2 forward batch-invariance; 16 backward flags; 22 backward vs fp64) |
| `bench.json` / `.log` | `bench_rope_qknorm.py --upstream <clone>`: median of CUDA events, µs |
| `prior_art.json` / `.log` | `prior_art_rope_qknorm.py`: vLLM 0.30.0 and FlashInfer 0.6.18.post1 on `[18720, 32, 128]` bf16 |
| `pytest.log` | `pytest tests/models/vidu_s3 -q`: 75 passed, 4 skipped (real-weight tests of #1043) |
| `gpu.txt` | GPU and driver |
| `pow_probe/` | out-of-tree probe: golden `pow256_f32` vs Triton `libdevice.pow` (fusion off) over all 131,328 exponents `2i/w`, w = 2..1024, plus 2^20 random exponents in [0, 1) |

## h100/ (1x NVIDIA H100 94 GB, cc 9.0, torch 2.13.0+cu130, Triton 3.7.1)

Copied unchanged from the public results commit `e89f67d7d` (`results/s1-r1/`). The H100 run used handoff commit
`f43e3ff7e`; for every file this PR touches, it equals `1bb14554d` except the one-line module docstring of
`rl_engine/backends/cuda/vidu_s3/__init__.py`. No released clone on H100, so the gates ran without `--upstream`:
row 10 204/204, row 09 58/58 (the B200 counts minus the 126 and 18 released comparisons). H100 bits are compared
with the golden on the same H100 only.

## charts/

`accuracy.png` (row 09 gradients and forward vs fp64, prior art) and `performance.png` (rows 09/10 latency), both from
the B200 files above, rendered with the head's `plot_rope_qknorm.py`.
