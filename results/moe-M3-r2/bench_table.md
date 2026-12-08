H100: {'device': 'NVIDIA H100', 'torch': '2.14.1+cu130', 'triton': '3.8.0', 'contract': 'inkling2-moe-triton-v2:bf16-mma-fp32-acc-sequential-k,no-splitk,no-autotune,gemm-bm128-bn256-bk64;gate_up=round-bf16,act-fp32(aten-op-order);wgrad=fixed-row-order-br32,dense-chunks>=1024rows-to-1024programs-in-order;fp32-out-or-split=bn128;narrow-n=bn-next-pow2>=32;split=presplit-hi-mid-lo,lo-mid-hi-order;sm90=warps8,gather-via-index_select+bf16-experts=torch._grouped_mm[cutlass,no-split-k]'}

### EP1 T=64

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.066 | 0.399 |
| torch_fwd_ms | 1.077 | 0.495 |
| scalar_c_fwd_ms | - | 15.635 |
| triton_fwd_bwd_ms | 3.229 | 1.605 |
| torch_fwd_bwd_ms | 3.294 | 1.780 |
| scalar_c_fwd_bwd_ms | - | 267.092 |
| triton_gate_up_act_ms | 0.712 | 0.273 |
| torch_gate_up_gemm_ms | 0.668 | 0.282 |
| sglang_gate_up_gemm_ms | 0.685 | 0.231 |
| triton_down_ms | 0.361 | 0.156 |
| torch_down_gemm_ms | 0.346 | 0.157 |
| sglang_down_gemm_ms | 0.372 | 0.137 |
| triton_bwd_gemms_ms | 2.214 | 1.007 |
| torch_bwd_gemms_ms | 2.034 | 1.097 |
| triton_router_fwd_ms | 0.098 | 0.061 |
| torch_router_fwd_ms | 0.030 | 0.019 |
| triton_router_fwd_bwd_ms | 0.774 | 0.551 |
| torch_fp32_router_fwd_bwd_ms | 0.452 | 0.604 |
| torch_hi_mid_router_fwd_bwd_ms | 0.349 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.351 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=1024

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.232 | 0.435 |
| torch_fwd_ms | 1.643 | 0.657 |
| scalar_c_fwd_ms | - | 242.190 |
| triton_fwd_bwd_ms | 3.902 | 1.787 |
| torch_fwd_bwd_ms | 5.052 | 2.329 |
| scalar_c_fwd_bwd_ms | - | 4174.543 |
| triton_gate_up_act_ms | 0.813 | 0.314 |
| torch_gate_up_gemm_ms | 0.746 | 0.292 |
| sglang_gate_up_gemm_ms | 0.783 | 0.299 |
| triton_down_ms | 0.411 | 0.168 |
| torch_down_gemm_ms | 0.395 | 0.161 |
| sglang_down_gemm_ms | 0.429 | 0.178 |
| triton_bwd_gemms_ms | 2.683 | 1.147 |
| torch_bwd_gemms_ms | 2.490 | 1.138 |
| triton_router_fwd_ms | 0.093 | 0.062 |
| torch_router_fwd_ms | 0.029 | 0.017 |
| triton_router_fwd_bwd_ms | 0.875 | 0.833 |
| torch_fp32_router_fwd_bwd_ms | 0.425 | 0.538 |
| torch_hi_mid_router_fwd_bwd_ms | 0.247 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.300 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.681 | 0.719 |
| torch_fwd_ms | 3.412 | 1.343 |
| scalar_c_fwd_ms | - | 967.234 |
| triton_fwd_bwd_ms | 5.102 | 2.555 |
| torch_fwd_bwd_ms | 9.578 | 4.762 |
| scalar_c_fwd_bwd_ms | - | 18041.193 |
| triton_gate_up_act_ms | 1.099 | 0.516 |
| torch_gate_up_gemm_ms | 0.950 | 0.365 |
| sglang_gate_up_gemm_ms | 1.056 | 0.613 |
| triton_down_ms | 0.526 | 0.233 |
| torch_down_gemm_ms | 0.516 | 0.198 |
| sglang_down_gemm_ms | 0.568 | 0.410 |
| triton_bwd_gemms_ms | 3.567 | 1.650 |
| torch_bwd_gemms_ms | 3.004 | 1.482 |
| triton_router_fwd_ms | 0.091 | 0.070 |
| torch_router_fwd_ms | 0.030 | 0.020 |
| triton_router_fwd_bwd_ms | 0.932 | 0.820 |
| torch_fp32_router_fwd_bwd_ms | 0.457 | 0.713 |
| torch_hi_mid_router_fwd_bwd_ms | 0.372 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.476 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 4.548 | 2.148 |
| torch_fwd_ms | 11.258 | 4.999 |
| triton_fwd_bwd_ms | 14.058 | 7.295 |
| torch_fwd_bwd_ms | 31.597 | 15.329 |
| triton_gate_up_act_ms | 2.772 | 1.475 |
| torch_gate_up_gemm_ms | 2.502 | 1.019 |
| sglang_gate_up_gemm_ms | 2.613 | 2.344 |
| triton_down_ms | 1.396 | 0.616 |
| torch_down_gemm_ms | 1.395 | 0.550 |
| sglang_down_gemm_ms | 1.459 | 1.120 |
| triton_bwd_gemms_ms | 7.994 | 4.305 |
| torch_bwd_gemms_ms | 7.606 | 3.919 |
| triton_router_fwd_ms | 0.122 | 0.084 |
| torch_router_fwd_ms | 0.066 | 0.034 |
| triton_router_fwd_bwd_ms | 0.827 | 1.808 |
| torch_fp32_router_fwd_bwd_ms | 0.946 | 1.326 |
| torch_hi_mid_router_fwd_bwd_ms | 0.878 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 1.225 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP8 rank, T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 0.976 | 0.505 |
| torch_fwd_ms | 2.694 | 1.097 |
| triton_fwd_bwd_ms | 3.016 | 1.656 |
| torch_fwd_bwd_ms | 7.524 | 3.541 |
| triton_vs_torch_bitwise | True | True |

### EP8 rank, T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 3.927 | 1.844 |
| torch_fwd_ms | 10.511 | 4.453 |
| triton_fwd_bwd_ms | 11.345 | 6.150 |
| torch_fwd_bwd_ms | 29.293 | 12.166 |
| triton_vs_torch_bitwise | True | True |

