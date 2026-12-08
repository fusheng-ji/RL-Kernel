H100: {'device': 'NVIDIA H100', 'torch': '2.14.1+cu130', 'triton': '3.8.0', 'contract': 'inkling2-moe-triton-v2:bf16-mma-fp32-acc-sequential-k,no-splitk,no-autotune,gemm-bm128-bn256-bk64;gate_up=round-bf16,act-fp32(aten-op-order);wgrad=fixed-row-order-br32,dense-chunks>=1024rows-to-1024programs-in-order;fp32-out-or-split=bn128;narrow-n=bn-next-pow2>=32;split=presplit-hi-mid-lo,lo-mid-hi-order;sm90=warps8,gather-via-index_select+bf16-experts=torch._grouped_mm[cutlass,no-split-k]'}

### EP1 T=64

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.066 | 0.399 |
| torch_fwd_ms | 1.073 | 0.495 |
| scalar_c_fwd_ms | - | 15.635 |
| triton_fwd_bwd_ms | 3.236 | 1.605 |
| torch_fwd_bwd_ms | 3.303 | 1.780 |
| scalar_c_fwd_bwd_ms | - | 267.092 |
| triton_gate_up_act_ms | 0.710 | 0.273 |
| torch_gate_up_gemm_ms | 0.668 | 0.282 |
| sglang_gate_up_gemm_ms | 0.684 | 0.231 |
| triton_down_ms | 0.363 | 0.156 |
| torch_down_gemm_ms | 0.344 | 0.157 |
| sglang_down_gemm_ms | 0.371 | 0.137 |
| triton_bwd_gemms_ms | 2.200 | 1.007 |
| torch_bwd_gemms_ms | 2.047 | 1.097 |
| triton_router_fwd_ms | 0.093 | 0.061 |
| torch_router_fwd_ms | 0.029 | 0.019 |
| triton_router_fwd_bwd_ms | 0.802 | 0.551 |
| torch_fp32_router_fwd_bwd_ms | 0.460 | 0.604 |
| torch_hi_mid_router_fwd_bwd_ms | 0.345 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.313 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=1024

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.232 | 0.435 |
| torch_fwd_ms | 1.644 | 0.657 |
| scalar_c_fwd_ms | - | 242.190 |
| triton_fwd_bwd_ms | 3.940 | 1.787 |
| torch_fwd_bwd_ms | 5.089 | 2.329 |
| scalar_c_fwd_bwd_ms | - | 4174.543 |
| triton_gate_up_act_ms | 0.815 | 0.314 |
| torch_gate_up_gemm_ms | 0.744 | 0.292 |
| sglang_gate_up_gemm_ms | 0.777 | 0.299 |
| triton_down_ms | 0.413 | 0.168 |
| torch_down_gemm_ms | 0.395 | 0.161 |
| sglang_down_gemm_ms | 0.427 | 0.178 |
| triton_bwd_gemms_ms | 2.687 | 1.147 |
| torch_bwd_gemms_ms | 2.502 | 1.138 |
| triton_router_fwd_ms | 0.093 | 0.062 |
| torch_router_fwd_ms | 0.028 | 0.017 |
| triton_router_fwd_bwd_ms | 0.913 | 0.833 |
| torch_fp32_router_fwd_bwd_ms | 0.425 | 0.538 |
| torch_hi_mid_router_fwd_bwd_ms | 0.232 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.282 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.682 | 0.719 |
| torch_fwd_ms | 3.410 | 1.343 |
| scalar_c_fwd_ms | - | 967.234 |
| triton_fwd_bwd_ms | 4.989 | 2.555 |
| torch_fwd_bwd_ms | 9.672 | 4.762 |
| scalar_c_fwd_bwd_ms | - | 18041.193 |
| triton_gate_up_act_ms | 1.101 | 0.516 |
| torch_gate_up_gemm_ms | 0.951 | 0.365 |
| sglang_gate_up_gemm_ms | 1.044 | 0.613 |
| triton_down_ms | 0.525 | 0.233 |
| torch_down_gemm_ms | 0.505 | 0.198 |
| sglang_down_gemm_ms | 0.559 | 0.410 |
| triton_bwd_gemms_ms | 3.547 | 1.650 |
| torch_bwd_gemms_ms | 2.868 | 1.482 |
| triton_router_fwd_ms | 0.091 | 0.070 |
| torch_router_fwd_ms | 0.028 | 0.020 |
| triton_router_fwd_bwd_ms | 1.063 | 0.820 |
| torch_fp32_router_fwd_bwd_ms | 0.519 | 0.713 |
| torch_hi_mid_router_fwd_bwd_ms | 0.359 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.457 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 4.278 | 2.148 |
| torch_fwd_ms | 10.999 | 4.999 |
| triton_fwd_bwd_ms | 13.211 | 7.295 |
| torch_fwd_bwd_ms | 30.827 | 15.329 |
| triton_gate_up_act_ms | 2.570 | 1.475 |
| torch_gate_up_gemm_ms | 2.309 | 1.019 |
| sglang_gate_up_gemm_ms | 2.503 | 2.344 |
| triton_down_ms | 1.285 | 0.616 |
| torch_down_gemm_ms | 1.308 | 0.550 |
| sglang_down_gemm_ms | 1.353 | 1.120 |
| triton_bwd_gemms_ms | 7.541 | 4.305 |
| torch_bwd_gemms_ms | 7.081 | 3.919 |
| triton_router_fwd_ms | 0.125 | 0.084 |
| torch_router_fwd_ms | 0.066 | 0.034 |
| triton_router_fwd_bwd_ms | 0.940 | 1.808 |
| torch_fp32_router_fwd_bwd_ms | 0.944 | 1.326 |
| torch_hi_mid_router_fwd_bwd_ms | 0.867 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 1.227 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP8 rank, T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 0.923 | 0.505 |
| torch_fwd_ms | 2.647 | 1.097 |
| triton_fwd_bwd_ms | 2.746 | 1.656 |
| torch_fwd_bwd_ms | 7.383 | 3.541 |
| triton_vs_torch_bitwise | True | True |

### EP8 rank, T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 3.821 | 1.844 |
| torch_fwd_ms | 10.380 | 4.453 |
| triton_fwd_bwd_ms | 11.032 | 6.150 |
| torch_fwd_bwd_ms | 28.754 | 12.166 |
| triton_vs_torch_bitwise | True | True |

