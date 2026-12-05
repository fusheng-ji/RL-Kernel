H100: {'device': 'NVIDIA H100', 'torch': '2.14.1+cu130', 'triton': '3.8.0', 'contract': 'inkling2-moe-triton-v2:bf16-mma-fp32-acc-sequential-k,no-splitk,no-autotune,gemm-bm128-bn256-bk64;gate_up=round-bf16,act-fp32(aten-op-order);wgrad=fixed-row-order-br32,dense-chunks>=1024rows-to-1024programs-in-order;fp32-out-or-split=bn128;narrow-n=bn-next-pow2>=32;split=presplit-hi-mid-lo,lo-mid-hi-order;sm90=warps8,gather-via-index_select'}

### EP1 T=64

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.151 | 0.399 |
| torch_fwd_ms | 1.070 | 0.495 |
| scalar_c_fwd_ms | - | 15.635 |
| triton_fwd_bwd_ms | 3.445 | 1.605 |
| torch_fwd_bwd_ms | 3.296 | 1.780 |
| scalar_c_fwd_bwd_ms | - | 267.092 |
| triton_gate_up_act_ms | 0.775 | 0.273 |
| torch_gate_up_gemm_ms | 0.667 | 0.282 |
| sglang_gate_up_gemm_ms | 0.685 | 0.231 |
| triton_down_ms | 0.415 | 0.156 |
| torch_down_gemm_ms | 0.344 | 0.157 |
| sglang_down_gemm_ms | 0.371 | 0.137 |
| triton_bwd_gemms_ms | 2.181 | 1.007 |
| torch_bwd_gemms_ms | 2.036 | 1.097 |
| triton_router_fwd_ms | 0.098 | 0.061 |
| torch_router_fwd_ms | 0.029 | 0.019 |
| triton_router_fwd_bwd_ms | 0.956 | 0.551 |
| torch_fp32_router_fwd_bwd_ms | 0.387 | 0.604 |
| torch_hi_mid_router_fwd_bwd_ms | 0.345 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.321 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=1024

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.317 | 0.435 |
| torch_fwd_ms | 1.636 | 0.657 |
| scalar_c_fwd_ms | - | 242.190 |
| triton_fwd_bwd_ms | 4.173 | 1.787 |
| torch_fwd_bwd_ms | 5.065 | 2.329 |
| scalar_c_fwd_bwd_ms | - | 4174.543 |
| triton_gate_up_act_ms | 0.891 | 0.314 |
| torch_gate_up_gemm_ms | 0.742 | 0.292 |
| sglang_gate_up_gemm_ms | 0.772 | 0.299 |
| triton_down_ms | 0.465 | 0.168 |
| torch_down_gemm_ms | 0.395 | 0.161 |
| sglang_down_gemm_ms | 0.425 | 0.178 |
| triton_bwd_gemms_ms | 2.680 | 1.147 |
| torch_bwd_gemms_ms | 2.509 | 1.138 |
| triton_router_fwd_ms | 0.091 | 0.062 |
| torch_router_fwd_ms | 0.029 | 0.017 |
| triton_router_fwd_bwd_ms | 0.857 | 0.833 |
| torch_fp32_router_fwd_bwd_ms | 0.413 | 0.538 |
| torch_hi_mid_router_fwd_bwd_ms | 0.236 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.277 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 1.722 | 0.719 |
| torch_fwd_ms | 3.406 | 1.343 |
| scalar_c_fwd_ms | - | 967.234 |
| triton_fwd_bwd_ms | 5.668 | 2.555 |
| torch_fwd_bwd_ms | 9.643 | 4.762 |
| scalar_c_fwd_bwd_ms | - | 18041.193 |
| triton_gate_up_act_ms | 1.147 | 0.516 |
| torch_gate_up_gemm_ms | 0.946 | 0.365 |
| sglang_gate_up_gemm_ms | 1.038 | 0.613 |
| triton_down_ms | 0.564 | 0.233 |
| torch_down_gemm_ms | 0.500 | 0.198 |
| sglang_down_gemm_ms | 0.558 | 0.410 |
| triton_bwd_gemms_ms | 3.532 | 1.650 |
| torch_bwd_gemms_ms | 2.890 | 1.482 |
| triton_router_fwd_ms | 0.089 | 0.070 |
| torch_router_fwd_ms | 0.029 | 0.020 |
| triton_router_fwd_bwd_ms | 0.807 | 0.820 |
| torch_fp32_router_fwd_bwd_ms | 0.494 | 0.713 |
| torch_hi_mid_router_fwd_bwd_ms | 0.367 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 0.470 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP1 T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 4.153 | 2.148 |
| torch_fwd_ms | 10.953 | 4.999 |
| triton_fwd_bwd_ms | 13.110 | 7.295 |
| torch_fwd_bwd_ms | 30.749 | 15.329 |
| triton_gate_up_act_ms | 2.591 | 1.475 |
| torch_gate_up_gemm_ms | 2.318 | 1.019 |
| sglang_gate_up_gemm_ms | 2.489 | 2.344 |
| triton_down_ms | 1.202 | 0.616 |
| torch_down_gemm_ms | 1.310 | 0.550 |
| sglang_down_gemm_ms | 1.367 | 1.120 |
| triton_bwd_gemms_ms | 7.401 | 4.305 |
| torch_bwd_gemms_ms | 7.122 | 3.919 |
| triton_router_fwd_ms | 0.120 | 0.084 |
| torch_router_fwd_ms | 0.067 | 0.034 |
| triton_router_fwd_bwd_ms | 0.941 | 1.808 |
| torch_fp32_router_fwd_bwd_ms | 0.945 | 1.326 |
| torch_hi_mid_router_fwd_bwd_ms | 0.873 | - |
| torch_hi_mid_lo_router_fwd_bwd_ms | 1.220 | - |
| triton_vs_torch_bitwise | True | True |
| sglang_vs_torch_gate_up_bitwise | True | True |

### EP8 rank, T=4096

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 0.917 | 0.505 |
| torch_fwd_ms | 2.625 | 1.097 |
| triton_fwd_bwd_ms | 2.771 | 1.656 |
| torch_fwd_bwd_ms | 7.371 | 3.541 |
| triton_vs_torch_bitwise | True | True |

### EP8 rank, T=16384

| metric | H100 | B200 (reference) |
| --- | --- | --- |
| triton_fwd_ms | 3.532 | 1.844 |
| torch_fwd_ms | 10.358 | 4.453 |
| triton_fwd_bwd_ms | 10.474 | 6.150 |
| torch_fwd_bwd_ms | 28.696 | 12.166 |
| triton_vs_torch_bitwise | True | True |

