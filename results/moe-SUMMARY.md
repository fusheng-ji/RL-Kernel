# INK-56 moe-kernels on H100 (handoff `da765fdce`), TAG r1

Run 2026-12-04/05 on node-a / node-b of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image (`miles-inkling2-mini.sqsh`, H0 digest `sha256:0a106222...`), one Miles-image step per node holding its 4 GPUs (no `--overlap`), each stage pinned to one GPU of that step, nothing else on that GPU. Card 0 of node-a after WS1, 12-04 21:52-21:55 CET; M3 alone on that card. SGLang file `inkling_moe.py` from
`99f0be56` fetched on the login node, sha256 `e958f503...` as in the README.

| Stage | rc | Gate lines |
|---|---|---|
| M0 | rc=0 | VERSIONS_AS_IMAGE; CODE_OK |
| M1 | rc=0 | CODE_OK; 83 passed, 17 skipped in 48.12s ======================== |
| M2 | rc=0 | CODE_OK; RUNS_IDENTICAL |
| M3 | rc=0 | CODE_OK |

M1 skips 17 tests, each by its own reason: 12 `test_dense_linear.py:177` and 3 `test_moe_triton.py:294` (SM100-only
properties), 1 no `_C` with the INK-27 kernels, 1 no CUDA router extension (B200 image: 98 passed, 2 skipped).

M3 (`moe-M3/bench_table.md`):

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



Dense (`moe-M3/dense_train_table.md`, `dense_decode_table.md`):

| layer | T | fast_fwd_gpu_ms H100 / B200 | det_fwd_gpu_ms H100 / B200 | cublas_fwd_gpu_ms H100 / B200 | fast_fwd_bwd_gpu_ms H100 / B200 | det_fwd_bwd_gpu_ms H100 / B200 | cublas_fwd_bwd_gpu_ms H100 / B200 | fast_fwd_ms H100 / B200 | fast_rel_err H100 / B200 | fast_vs_det_bitwise H100 / B200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wq | 4096 | 0.0817 / 0.0487 | 4.6 / 0.363 | 0.0811 / 0.0438 | 0.364 / 0.173 | 7.54 / 1.82 | 0.241 / 0.113 | 0.158 / 0.099 | 0.00166 / 0.00166 | False / False |
| wq | 16384 | 0.302 / 0.154 | 18.1 / 1.41 | 0.309 / 0.14 | 1.05 / 0.533 | 29.7 / 7.12 | 0.931 / 0.436 | 0.378 / 0.198 | 0.00166 / 0.00166 | False / False |
| wk/wv | 4096 | 0.0327 / 0.0231 | 1.54 / 0.131 | 0.031 / 0.0192 | 0.141 / 0.07 | 2.57 / 0.633 | 0.0896 / 0.0475 | 0.103 / 0.0695 | 0.00166 / 0.00166 | False / False |
| wk/wv | 16384 | 0.108 / 0.0638 | 6.17 / 0.481 | 0.106 / 0.0557 | 0.469 / 0.236 | 10.3 / 2.45 | 0.319 / 0.154 | 0.181 / 0.109 | 0.00166 / 0.00166 | False / False |
| wr | 4096 | 0.0303 / 0.0207 | 0.594 / 0.0639 | 0.0166 / 0.013 | 0.0748 / 0.0476 | 1.05 / 0.294 | 0.0476 / 0.0292 | 0.102 / 0.0678 | 0.00166 / 0.00166 | False / False |
| wr | 16384 | 0.0699 / 0.0359 | 2.31 / 0.197 | 0.0556 / 0.0274 | 0.257 / 0.129 | 4.09 / 1.1 | 0.178 / 0.0913 | 0.144 / 0.0856 | 0.00166 / 0.00166 | False / False |
| sink | 4096 | 0.0191 / 0.0119 | 0.238 / 0.0308 | 0.012 / 0.00882 | 0.0472 / 0.0351 | 0.461 / 0.186 | 0.0327 / 0.0242 | 0.0923 / 0.0666 | 0.00165 / 0.00166 | False / False |
| sink | 16384 | 0.0468 / 0.014 | 0.405 / 0.0475 | 0.0458 / 0.0121 | 0.141 / 0.0736 | 1.29 / 0.731 | 0.132 / 0.0524 | 0.12 / 0.0656 | 0.00167 / 0.00166 | False / False |
| wo | 4096 | 0.105 / 0.0436 | 4.6 / 0.363 | 0.079 / 0.0394 | 0.367 / 0.174 | 7.54 / 1.81 | 0.241 / 0.114 | 0.179 / 0.0871 | 0.00166 / 0.00166 | False / False |
| wo | 16384 | 0.301 / 0.151 | 17.9 / 1.4 | 0.296 / 0.139 | 1.07 / 0.534 | 29.6 / 7.12 | 0.92 / 0.433 | 0.376 / 0.192 | 0.00166 / 0.00166 | False / False |
| ctrl_down | 4096 | 0.0279 / 0.0171 | 0.465 / 0.0539 | 0.0142 / 0.0127 | 0.0794 / 0.0501 | 0.725 / 0.219 | 0.0659 / 0.0294 | 0.0992 / 0.0691 | 0.00166 / 0.00167 | False / False |
| ctrl_down | 16384 | 0.0849 / 0.0328 | 0.821 / 0.0914 | 0.0839 / 0.0314 | 0.268 / 0.121 | 1.83 / 0.649 | 0.246 / 0.0916 | 0.157 / 0.0753 | 0.00166 / 0.00166 | False / False |
| ctrl_gain | 4096 | 0.0162 / 0.0126 | 0.128 / 0.0293 | 0.0135 / 0.00899 | 0.0471 / 0.0356 | 0.348 / 0.153 | 0.0292 / 0.0219 | 0.0926 / 0.0626 | 0.00166 / 0.00166 | False / False |
| ctrl_gain | 16384 | 0.0474 / 0.0285 | 0.511 / 0.1 | 0.0465 / 0.019 | 0.151 / 0.0744 | 1.18 / 0.477 | 0.131 / 0.0557 | 0.114 / 0.0748 | 0.00166 / 0.00166 | False / False |
| router | 4096 | 0.0202 / 0.0152 | 0.236 / 0.0306 | 0.0121 / 0.01 | 0.14 / 0.0856 | 0.603 / 0.218 | 0.212 / 0.11 | 0.0948 / 0.063 | 2.38e-06 / 2.39e-06 | False / False |
| router | 16384 | 0.0539 / 0.0195 | 0.776 / 0.0788 | 0.0516 / 0.0149 | 0.456 / 0.199 | 2.21 / 0.766 | 0.858 / 0.322 | 0.126 / 0.0705 | 2.39e-06 / 2.38e-06 | False / False |
| lm_head | 1024 | 1.57 / 1.04 | 71.9 / 5.45 | 3.42 / 3.03 | 23.4 / 10.2 | 191 / 33.6 | 32.7 / 22 | 1.65 / 1.09 | 2.39e-06 / 2.39e-06 | False / False |


| layer | T | fast_fwd_gpu_ms H100 / B200 | det_fwd_gpu_ms H100 / B200 | cublas_fwd_gpu_ms H100 / B200 | fast_fwd_bwd_gpu_ms H100 / B200 | det_fwd_bwd_gpu_ms H100 / B200 | cublas_fwd_bwd_gpu_ms H100 / B200 | fast_fwd_ms H100 / B200 | fast_rel_err H100 / B200 | fast_vs_det_bitwise H100 / B200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wq | 1 | 0.0284 / 0.0191 | 0.239 / 0.0292 | 0.0116 / 0.00867 | 0.068 / 0.0454 | 0.378 / 0.107 | 0.0313 / 0.0211 | 0.0956 / 0.0659 | 0.00169 / 0.00167 | False / False |
| wq | 16 | 0.0287 / 0.0188 | 0.236 / 0.0302 | 0.0117 / 0.00838 | 0.0686 / 0.0454 | 0.374 / 0.113 | 0.0268 / 0.0188 | 0.0965 / 0.0648 | 0.00167 / 0.00166 | False / False |
| wq | 256 | 0.0295 / 0.0206 | 0.409 / 0.047 | 0.0131 / 0.00918 | 0.0732 / 0.0487 | 0.706 / 0.16 | 0.0331 / 0.021 | 0.0956 / 0.0651 | 0.00166 / 0.00166 | False / False |
| wk/wv | 1 | 0.0286 / 0.0186 | 0.24 / 0.031 | 0.0118 / 0.0124 | 0.0466 / 0.0348 | 0.299 / 0.0599 | 0.0207 / 0.0186 | 0.092 / 0.0639 | 0.00173 / 0.00163 | False / True |
| wk/wv | 16 | 0.0288 / 0.0187 | 0.236 / 0.0302 | 0.0116 / 0.0107 | 0.0466 / 0.0332 | 0.285 / 0.0596 | 0.0188 / 0.0167 | 0.0948 / 0.0626 | 0.00164 / 0.00166 | False / False |
| wk/wv | 256 | 0.0293 / 0.0202 | 0.237 / 0.0309 | 0.0116 / 0.00885 | 0.0491 / 0.0367 | 0.343 / 0.0799 | 0.0224 / 0.0165 | 0.0948 / 0.065 | 0.00166 / 0.00166 | False / False |
| wr | 1 | 0.0285 / 0.0186 | 0.24 / 0.0307 | 0.0117 / 0.00882 | 0.0406 / 0.0324 | 0.262 / 0.0455 | 0.0175 / 0.0126 | 0.0941 / 0.064 | 0.00169 / 0.00166 | False / True |
| wr | 16 | 0.0288 / 0.0184 | 0.236 / 0.0304 | 0.0116 / 0.00981 | 0.0404 / 0.0305 | 0.259 / 0.0472 | 0.0168 / 0.0137 | 0.094 / 0.0609 | 0.00165 / 0.00166 | False / False |
| wr | 256 | 0.0293 / 0.0187 | 0.237 / 0.0307 | 0.0117 / 0.0087 | 0.0435 / 0.033 | 0.284 / 0.0553 | 0.0189 / 0.0138 | 0.0967 / 0.0622 | 0.00166 / 0.00166 | False / False |
| sink | 1 | 0.018 / 0.0103 | 0.228 / 0.0301 | 0.0116 / 0.00883 | 0.0264 / 0.0205 | 0.237 / 0.0383 | 0.0159 / 0.0123 | 0.088 / 0.0575 | 0.002 / 0.002 | True / True |
| sink | 16 | 0.0187 / 0.0118 | 0.233 / 0.0309 | 0.0118 / 0.00829 | 0.0271 / 0.0222 | 0.243 / 0.0392 | 0.0153 / 0.0127 | 0.0908 / 0.0626 | 0.00167 / 0.00167 | True / True |
| sink | 256 | 0.0189 / 0.0104 | 0.235 / 0.0306 | 0.0116 / 0.00832 | 0.0297 / 0.0228 | 0.253 / 0.0453 | 0.0163 / 0.0127 | 0.0877 / 0.0572 | 0.00166 / 0.00166 | False / False |
| wo | 1 | 0.0353 / 0.0225 | 0.317 / 0.0374 | 0.0125 / 0.00941 | 0.0685 / 0.0458 | 0.43 / 0.105 | 0.0316 / 0.0229 | 0.102 / 0.0644 | 0.00166 / 0.00165 | False / False |
| wo | 16 | 0.0354 / 0.0227 | 0.312 / 0.0373 | 0.0119 / 0.00915 | 0.0684 / 0.0452 | 0.423 / 0.105 | 0.0266 / 0.0186 | 0.1 / 0.0676 | 0.00166 / 0.00166 | False / False |
| wo | 256 | 0.0362 / 0.0232 | 0.542 / 0.0394 | 0.0131 / 0.0112 | 0.0736 / 0.048 | 0.793 / 0.172 | 0.0332 / 0.022 | 0.107 / 0.0732 | 0.00166 / 0.00166 | False / False |
| ctrl_down | 1 | 0.0252 / 0.0149 | 0.471 / 0.0515 | 0.0117 / 0.00894 | 0.0353 / 0.0261 | 0.482 / 0.0614 | 0.0166 / 0.0126 | 0.09 / 0.0633 | 0.00161 / 0.00157 | True / True |
| ctrl_down | 16 | 0.0264 / 0.0165 | 0.462 / 0.0515 | 0.0119 / 0.00915 | 0.036 / 0.0252 | 0.477 / 0.0599 | 0.016 / 0.0127 | 0.092 / 0.0652 | 0.00165 / 0.00165 | False / True |
| ctrl_down | 256 | 0.0268 / 0.0164 | 0.463 / 0.0531 | 0.0118 / 0.00878 | 0.0382 / 0.0282 | 0.489 / 0.0696 | 0.0181 / 0.0128 | 0.0934 / 0.0623 | 0.00167 / 0.00166 | False / False |
| ctrl_gain | 1 | 0.0115 / 0.0089 | 0.0144 / 0.00832 | 0.0113 / 0.0085 | 0.0254 / 0.023 | 0.0983 / 0.0554 | 0.0156 / 0.0125 | 0.0887 / 0.0573 | 0.00166 / 0.00166 | True / False |
| ctrl_gain | 16 | 0.0113 / 0.0084 | 0.0144 / 0.00845 | 0.0111 / 0.0088 | 0.0258 / 0.0222 | 0.0993 / 0.0556 | 0.0148 / 0.0121 | 0.0873 / 0.0613 | 0.00165 / 0.00165 | False / False |
| ctrl_gain | 256 | 0.0117 / 0.00974 | 0.0204 / 0.00827 | 0.0112 / 0.00838 | 0.0284 / 0.0231 | 0.114 / 0.0593 | 0.0164 / 0.0132 | 0.0882 / 0.0615 | 0.00166 / 0.00166 | False / False |
| router | 1 | 0.0181 / 0.0148 | 0.238 / 0.0287 | 0.0117 / 0.00869 | 0.0316 / 0.0307 | 0.253 / 0.0388 | 0.0454 / 0.0413 | 0.0899 / 0.0608 | 2.35e-06 / 2.37e-06 | False / False |
| router | 16 | 0.0184 / 0.0143 | 0.233 / 0.0288 | 0.0115 / 0.00888 | 0.032 / 0.0291 | 0.252 / 0.0411 | 0.0486 / 0.0433 | 0.0876 / 0.0628 | 2.4e-06 / 2.41e-06 | False / False |
| router | 256 | 0.0191 / 0.0146 | 0.235 / 0.0291 | 0.0117 / 0.00893 | 0.0397 / 0.0333 | 0.27 / 0.0496 | 0.0562 / 0.0538 | 0.087 / 0.0633 | 2.4e-06 / 2.39e-06 | False / False |
| lm_head | 64 | 0.614 / 0.189 | 4.54 / 0.377 | 0.661 / 0.32 | 7.46 / 4.05 | 25.9 / 6.13 | 9.47 / 4.44 | 0.576 / 0.236 | 2.38e-06 / 2.38e-06 | False / False |

## Revision r2 (handoff `6f06ca732`, library reuse), TAG r2

Run 2026-12-08 13:39-13:42 CET on node-b card 2 of a Miles-image step holding the node's 4 GPUs (no `--overlap`; cards 0 and 1 ran the miles-binding M2p / M0-v3 / M1-v3 stages), REPO = fresh clean clone at `6f06ca732`, SGLang input `inkling_moe.py` sha256 `e958f503...` (r1's). M3 alone on its card (`gpu_idle.txt`: visible=1 used_mib=0 compute_procs=0).

| Stage | rc | Gate lines |
|---|---|---|
| moe-M0-r2 | rc=0 | VERSIONS_AS_IMAGE; CODE_OK |
| moe-M1-r2 | rc=0 | CODE_OK; 121 passed, 17 skipped (r1's 17 skips, 0 failed) |
| moe-M2-r2 | rc=0 | CODE_OK; RUNS_IDENTICAL; SAME_AS_H100_R1 |
| moe-M3-r2 | rc=0 | CODE_OK (no gate) |

M3 reuse (`moe-M3-r2/reuse.txt`): the one-group `torch._grouped_mm` dense fwd / dX are batch invariant (228 cases each, 0 failures) and dW deterministic; skewed experts (one expert with 2047 ... 65536 rows) bitwise for gate/up fwd, down dX, dW2, dW13. Dense weight gradient by the library differs from the Triton fold above 1024 rows (as the README says, that gradient stays on Triton). Speed reuse vs Triton fwd+bwd: MoE EP1 T=1024 3.85 vs 4.07 ms, T=4096 5.02 vs 5.69, T=16384 15.56 vs 13.79; EP8 rank T=4096 3.15 vs 2.94, T=16384 11.17 vs 10.82; peak memory equal. Tables: `moe-M3-r2/bench_table.md`, `dense_*_table.md`.

## Revision r3 (handoff `ab1ea5990`, PR #1026: dense BF16 forward and dX back on Triton on SM90), TAG r3

Run 2026-12-08 21:46-21:52 CET on node-a card 0 of a Miles-image step holding the node's 4 GPUs (no `--overlap`), REPO = fresh clean clone at `ab1ea5990`, SGLang input `inkling_moe.py` sha256 `e958f503...` (r1's). M3 alone on its card (`gpu_idle.txt`: visible=1 used_mib=0 compute_procs=0).

| Stage | rc | Gate lines |
|---|---|---|
| moe-M0-r3 | rc=0 | VERSIONS_AS_IMAGE; CODE_OK; compile probe `"gate": true`, `"arch": "sm_90"` |
| moe-M1-r3 | rc=0 | CODE_OK; 123 passed, 17 skipped (r2: 121 passed, the same 17 skips; 0 failed); `dispatch.txt`: DISPATCH_OK arch=sm_90 dense=triton moe=grouped_mm bits=identical |
| moe-M2-r3 | rc=0 | CODE_OK; RUNS_IDENTICAL; SAME_AS_H100_R1 |
| moe-M3-r3 | rc=0 | CODE_OK (no gate) |

M3 dense paths (`moe-M3-r3/dense_paths_table.md`, GPU time of forward + dX + dW from a CUDA graph): shipped equals triton on SM90 (within 0.02 ms everywhere); forced `torch._grouped_mm` is 1.02-1.41x the Triton GPU time, most at 16k rows for wq (1.507 vs 1.068 ms) and wo (1.502 vs 1.093 ms). Eager autograd forward + backward is launch-bound below 16k rows (grouped_mm 0.80-0.90x of triton there) and 1.30x at 16k rows for wq / wo. Outputs and both gradients are bitwise equal across shipped / grouped_mm / triton for the 8 BF16 dense layers at 1 / 513 / 5000 rows.
