# INK-56 WS1 kernels on H100 (handoff `2b330492d`, code `e4071369d`, tree `000d2e723...`), TAG r1

Run 2026-12-04/05 on node-a / node-b of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image (`miles-inkling2-mini.sqsh`, H0 digest `sha256:0a106222...`), one Miles-image step per node holding its 4 GPUs (no `--overlap`), each stage pinned to one GPU of that step, nothing else on that GPU. Card 0 of node-a, 12-04 21:49-21:52 CET.

| Stage | Verdict | Seconds |
|---|---|---|
| W0 | PASS | 7s |
| W1 | PASS | 60s |
| W2 | PASS | 70s |
| W3 | PASS | 42s |

Versions (`W0/env.txt`): python 3.12.16; torch 2.14.1+cu130 cuda 13.0; triton 3.8.0; visible_gpus 1; device NVIDIA H100; capability 9.0; code_head e4071369d7385737e45c865da9692f8e08c018bf; code_tree 000d2e723a92818cd9ea31e4c6ee49b7c2b86064; `rl_engine_C_available False` (no build, as the README expects).

W2 (`compare.txt`):
```
two_processes_identical True
same_device_checks 26 failed []
informational_same_bits_as_b200 ink06_embedding 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink10_short_conv_c1024 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink10_short_conv_c2304 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink16_dynamic_kv_conv 2/3 ['coef_sha256', 'fwd_sha256']
informational_same_bits_as_b200 ink17_o_residual 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink32_lm_head_logprob 1/2 ['fwd_sha256']
informational_same_bits_as_b200 ink32_lm_head_tc_v2 0/2 []
informational_same_bits_as_b200 ink40_vocab_logprob 0/2 []
VERDICT PASS
```

W3 (`W3/bench.md`):

NVIDIA H100 (sm90), torch 2.14.1+cu130, median ms

- **ink06_embedding/T1**: native_sm90_available False, torch_fwd 0.005856, torch_fwd_bwd 0.3994, triton_fwd 0.005184, triton_fwd_bwd 0.4066
- **ink06_embedding/T16384**: native_sm90_available False, torch_fwd 0.0833, torch_fwd_bwd 1.118, triton_fwd 0.0824, triton_fwd_bwd 0.6537
- **ink06_embedding/T4096**: native_sm90_available False, torch_fwd 0.02566, torch_fwd_bwd 0.619, triton_fwd 0.02582, triton_fwd_bwd 0.4909
- **ink06_embedding/T64**: native_sm90_available False, torch_fwd 0.006112, torch_fwd_bwd 0.4014, triton_fwd 0.005792, triton_fwd_bwd 0.5046
- **ink10_short_conv_c1024/T1**: miles_fwd 0.231, miles_fwd_bwd 1.609, triton_fwd 0.008288, triton_fwd_bwd 0.6991
- **ink10_short_conv_c1024/T16384**: miles_fwd 1.483, miles_fwd_bwd 3.827, triton_fwd 0.06064, triton_fwd_bwd 0.629
- **ink10_short_conv_c1024/T4096**: miles_fwd 0.3211, miles_fwd_bwd 1.737, triton_fwd 0.02301, triton_fwd_bwd 0.7203
- **ink10_short_conv_c1024/T64**: miles_fwd 0.2376, miles_fwd_bwd 1.651, triton_fwd 0.009408, triton_fwd_bwd 0.7147
- **ink10_short_conv_c2304/T1**: miles_fwd 0.236, miles_fwd_bwd 1.357, triton_fwd 0.008384, triton_fwd_bwd 0.6124
- **ink10_short_conv_c2304/T16384**: miles_fwd 3.19, miles_fwd_bwd 8.059, triton_fwd 0.1241, triton_fwd_bwd 0.7639
- **ink10_short_conv_c2304/T4096**: miles_fwd 0.8579, miles_fwd_bwd 2.18, triton_fwd 0.03987, triton_fwd_bwd 0.7198
- **ink10_short_conv_c2304/T64**: miles_fwd 0.2371, miles_fwd_bwd 1.662, triton_fwd 0.009824, triton_fwd_bwd 0.7152
- **ink16_dynamic_kv_conv/T1**: miles_fwd 0.4372, miles_fwd_bwd 1.653, triton_fwd 0.09475, triton_fwd_bwd 1.084
- **ink16_dynamic_kv_conv/T16384**: miles_fwd 2.103, miles_fwd_bwd 4.803, triton_fwd 0.2012, triton_fwd_bwd 1.384
- **ink16_dynamic_kv_conv/T4096**: miles_fwd 0.4486, miles_fwd_bwd 2.691, triton_fwd 0.1106, triton_fwd_bwd 1.109
- **ink16_dynamic_kv_conv/T64**: miles_fwd 0.452, miles_fwd_bwd 2.617, triton_fwd 0.09741, triton_fwd_bwd 1.092
- **ink17_o_residual/T1**: cublas_fwd 0.01942, cublas_fwd_bwd 0.1887, triton_fwd 0.1599, triton_fwd_bwd 0.4838
- **ink17_o_residual/T16384**: cublas_fwd 0.3967, cublas_fwd_bwd 1.086, triton_fwd 5.732, triton_fwd_bwd 17.56
- **ink17_o_residual/T4096**: cublas_fwd 0.1008, cublas_fwd_bwd 0.3128, triton_fwd 1.506, triton_fwd_bwd 4.52
- **ink17_o_residual/T64**: cublas_fwd 0.01898, cublas_fwd_bwd 0.2839, triton_fwd 0.1615, triton_fwd_bwd 0.622
- **ink32_40_logprob/T1**: ink32_fused_fwd 0.3612, ink32_fused_fwd_bwd 0.4238, ink32_unfused_fwd 0.2586, ink32_unfused_fwd_bwd 0.8036, ink40_fused_fwd 0.3974, ink40_fused_fwd_bwd 1.363, ink40_unfused_fwd 0.8468, ink40_unfused_fwd_bwd 1.542
- **ink32_40_logprob/T1024**: ink32_fused_fwd 0.5455, ink32_fused_fwd_bwd 1.35, ink32_unfused_fwd 2.89, ink32_unfused_fwd_bwd 6.401, ink40_fused_fwd 0.7676, ink40_fused_fwd_bwd 1.567, ink40_unfused_fwd 4.305, ink40_unfused_fwd_bwd 9.275
- **ink32_40_logprob/T4096**: ink32_fused_fwd 1.726, ink32_fused_fwd_bwd 5.117, ink32_unfused_fwd 10.91, ink32_unfused_fwd_bwd 24.96, ink40_fused_fwd 2.764, ink40_fused_fwd_bwd 5.95, ink40_unfused_fwd 15.33, ink40_unfused_fwd_bwd 33.58
- **ink32_40_logprob/T64**: ink32_fused_fwd 0.3836, ink32_fused_fwd_bwd 0.4281, ink32_unfused_fwd 0.5924, ink32_unfused_fwd_bwd 0.8643, ink40_fused_fwd 0.405, ink40_fused_fwd_bwd 1.106, ink40_unfused_fwd 0.9828, ink40_unfused_fwd_bwd 1.873
- **ink32_lm_head/T1**: cublas_fwd 0.5249, cublas_fwd_bwd 3.083, ffma_fused_fwd 6.201, ffma_fused_fwd_bwd 18.66, ffma_fwd 6.208, ffma_fwd_bwd 19.35, tc_fwd 0.7336, tc_fwd_bwd 4.212
- **ink32_lm_head/T1024**: cublas_fwd 8.014, cublas_fwd_bwd 21.52, ffma_fused_fwd 28.89, ffma_fused_fwd_bwd 88.22, ffma_fwd 31.02, ffma_fwd_bwd 93.75, tc_fwd 2.422, tc_fwd_bwd 11.1
- **ink32_lm_head/T4096**: cublas_fwd 31.76, cublas_fwd_bwd 81.15, ffma_fused_fwd 101.8, ffma_fused_fwd_bwd 310.6, ffma_fwd 111.3, ffma_fwd_bwd 330.8, tc_fwd 9.45, tc_fwd_bwd 39.09
- **ink32_lm_head/T64**: cublas_fwd 0.8431, cublas_fwd_bwd 3.637, ffma_fused_fwd 6.225, ffma_fused_fwd_bwd 20.5, ffma_fwd 6.51, ffma_fwd_bwd 21.23, tc_fwd 0.7398, tc_fwd_bwd 4.379


Deviations: the stages ran inside one 4-GPU image step with `CUDA_VISIBLE_DEVICES=0` instead of `run_image_1gpu.sbatch`
(at runbook `2b330492d` that pins the card the same way); nothing rerun.
