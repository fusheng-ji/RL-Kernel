H100: {'device': 'NVIDIA B200', 'torch': '2.14.1+cu130', 'triton': '3.8.0', 'contract': 'inkling2-moe-triton-v2:bf16-mma-fp32-acc-sequential-k,no-splitk,no-autotune,gemm-bm128-bn256-bk64;gate_up=round-bf16,act-fp32(aten-op-order);wgrad=fixed-row-order-br32,dense-chunks>=1024rows-to-1024programs-in-order;fp32-out-or-split=bn128;narrow-n=bn-next-pow2>=32;split=presplit-hi-mid-lo,lo-mid-hi-order;sm90=warps8,gather-via-index_select'}

### EP1 T=64

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 0.401 | 0.399 |
| torch_fwd_ms | 0.494 | 0.495 |
| scalar_c_fwd_ms | - | 15.635 |
| triton_fwd_bwd_ms | 1.537 | 1.605 |
| torch_fwd_bwd_ms | 1.774 | 1.780 |
| scalar_c_fwd_bwd_ms | - | 267.092 |
| triton_gate_up_act_ms | 0.273 | 0.273 |
| torch_gate_up_gemm_ms | 0.282 | 0.282 |
| sglang_gate_up_gemm_ms | 0.229 | 0.231 |
| triton_down_ms | 0.154 | 0.156 |
| torch_down_gemm_ms | 0.158 | 0.157 |
| sglang_down_gemm_ms | 0.134 | 0.137 |
| triton_bwd_gemms_ms | 1.012 | 1.007 |
| torch_bwd_gemms_ms | 1.100 | 1.097 |
| triton_router_fwd_ms | 0.056 | 0.061 |
| torch_router_fwd_ms | 0.019 | 0.019 |
| triton_router_fwd_bwd_ms | 0.749 | 0.551 |
| torch_fp32_router_fwd_bwd_ms | 0.688 | 0.604 |
| torch_hi_mid_router_fwd_bwd_ms | 0.123 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.159 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=1024

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 0.447 | 0.435 |
| torch_fwd_ms | 0.659 | 0.657 |
| scalar_c_fwd_ms | - | 242.190 |
| triton_fwd_bwd_ms | 1.779 | 1.787 |
| torch_fwd_bwd_ms | 2.188 | 2.329 |
| scalar_c_fwd_bwd_ms | - | 4174.543 |
| triton_gate_up_act_ms | 0.318 | 0.314 |
| torch_gate_up_gemm_ms | 0.293 | 0.292 |
| sglang_gate_up_gemm_ms | 0.300 | 0.299 |
| triton_down_ms | 0.171 | 0.168 |
| torch_down_gemm_ms | 0.161 | 0.161 |
| sglang_down_gemm_ms | 0.177 | 0.178 |
| triton_bwd_gemms_ms | 1.156 | 1.147 |
| torch_bwd_gemms_ms | 1.137 | 1.138 |
| triton_router_fwd_ms | 0.054 | 0.062 |
| torch_router_fwd_ms | 0.017 | 0.017 |
| triton_router_fwd_bwd_ms | 0.915 | 0.833 |
| torch_fp32_router_fwd_bwd_ms | 0.643 | 0.538 |
| torch_hi_mid_router_fwd_bwd_ms | 0.113 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.155 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 0.724 | 0.719 |
| torch_fwd_ms | 1.349 | 1.343 |
| scalar_c_fwd_ms | - | 967.234 |
| triton_fwd_bwd_ms | 2.813 | 2.555 |
| torch_fwd_bwd_ms | 4.256 | 4.762 |
| scalar_c_fwd_bwd_ms | - | 18041.193 |
| triton_gate_up_act_ms | 0.520 | 0.516 |
| torch_gate_up_gemm_ms | 0.368 | 0.365 |
| sglang_gate_up_gemm_ms | 0.649 | 0.613 |
| triton_down_ms | 0.233 | 0.233 |
| torch_down_gemm_ms | 0.203 | 0.198 |
| sglang_down_gemm_ms | 0.387 | 0.410 |
| triton_bwd_gemms_ms | 1.677 | 1.650 |
| torch_bwd_gemms_ms | 1.450 | 1.482 |
| triton_router_fwd_ms | 0.056 | 0.070 |
| torch_router_fwd_ms | 0.019 | 0.020 |
| triton_router_fwd_bwd_ms | 0.549 | 0.820 |
| torch_fp32_router_fwd_bwd_ms | 0.562 | 0.713 |
| torch_hi_mid_router_fwd_bwd_ms | 0.129 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.179 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 2.095 | 2.148 |
| torch_fwd_ms | 4.780 | 4.999 |
| triton_fwd_bwd_ms | 7.526 | 7.295 |
| torch_fwd_bwd_ms | 13.084 | 15.329 |
| triton_gate_up_act_ms | 1.473 | 1.475 |
| torch_gate_up_gemm_ms | 1.018 | 1.019 |
| sglang_gate_up_gemm_ms | 2.084 | 2.344 |
| triton_down_ms | 0.611 | 0.616 |
| torch_down_gemm_ms | 0.538 | 0.550 |
| sglang_down_gemm_ms | 1.193 | 1.120 |
| triton_bwd_gemms_ms | 4.436 | 4.305 |
| torch_bwd_gemms_ms | 3.588 | 3.919 |
| triton_router_fwd_ms | 0.068 | 0.084 |
| torch_router_fwd_ms | 0.034 | 0.034 |
| triton_router_fwd_bwd_ms | 0.616 | 1.808 |
| torch_fp32_router_fwd_bwd_ms | 0.781 | 1.326 |
| torch_hi_mid_router_fwd_bwd_ms | 0.322 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.456 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP8 rank, T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 0.509 | 0.505 |
| torch_fwd_ms | 1.103 | 1.097 |
| triton_fwd_bwd_ms | 1.564 | 1.656 |
| torch_fwd_bwd_ms | 3.247 | 3.541 |
| triton_vs_torch_bitwise | True | True |

### EP8 rank, T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.881 | 1.844 |
| torch_fwd_ms | 4.389 | 4.453 |
| triton_fwd_bwd_ms | 6.029 | 6.150 |
| torch_fwd_bwd_ms | 12.321 | 12.166 |
| triton_vs_torch_bitwise | True | True |
