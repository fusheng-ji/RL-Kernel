# DSA sparse attention forward (k31-sparse-attn-tree-fp32-v1)

NVIDIA H100 (sm_90), torch 2.13.0+cu130, CUDA 13.0; history 8192, top-2048.

| layout | stack | check | result |
| --- | --- | --- | --- |
| nonabsorbed | strict | bitwise_vs_golden_gpu | True |
| nonabsorbed | strict | bitwise_vs_masked_reference | True |
| nonabsorbed | strict | row_alone_vs_batch | True |
| nonabsorbed | strict | shuffled_batch | True |
| nonabsorbed | strict | doubled_batch | True |
| nonabsorbed | strict | run_to_run | True |
| nonabsorbed | strict | decode_equals_prefill | True |
| nonabsorbed | strict | max_abs_err_vs_fp64 | 3.168e-08 |
| nonabsorbed | native | row_alone_vs_batch | False |
| nonabsorbed | native | shuffled_batch | True |
| nonabsorbed | native | doubled_batch | True |
| nonabsorbed | native | run_to_run | True |
| nonabsorbed | native | decode_equals_prefill | False |
| nonabsorbed | native | max_abs_err_vs_fp64 | 6.182e-04 |
| nonabsorbed | native | bitwise_vs_strict | False |
| absorbed | strict | bitwise_vs_golden_gpu | True |
| absorbed | strict | bitwise_vs_masked_reference | True |
| absorbed | strict | row_alone_vs_batch | True |
| absorbed | strict | shuffled_batch | True |
| absorbed | strict | doubled_batch | True |
| absorbed | strict | run_to_run | True |
| absorbed | strict | decode_equals_prefill | True |
| absorbed | strict | max_abs_err_vs_fp64 | 2.538e-07 |
| absorbed | native | row_alone_vs_batch | True |
| absorbed | native | shuffled_batch | True |
| absorbed | native | doubled_batch | True |
| absorbed | native | run_to_run | True |
| absorbed | native | decode_equals_prefill | True |
| absorbed | native | max_abs_err_vs_fp64 | 1.733e-03 |
| absorbed | native | bitwise_vs_strict | False |

| layout | tokens | strict ms | native ms |
| --- | --- | --- | --- |
| nonabsorbed | 1 | 0.418 | 0.152 |
| nonabsorbed | 16 | 0.597 | 0.465 |
| nonabsorbed | 128 | 1.726 | 3.386 |
| nonabsorbed | 512 | 6.674 | 13.400 |
| absorbed | 1 | 1.867 | 0.211 |
| absorbed | 16 | 2.350 | 0.332 |
| absorbed | 128 | 11.870 | 0.808 |
| absorbed | 512 | 42.031 | 2.854 |
