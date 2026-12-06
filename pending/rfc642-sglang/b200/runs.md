| run | mode | tp | pass | refused | forwards | sites | readback | shadow_q_k_gate | capture_rows | capture_eq_sglang | capture_max_abs_diff | capture_tp_ranks_identical | batch_vs_single |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| observe TP1 | observe | 1 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.029650211334228516 | None | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 16} |
| partial TP1 | partial | 1 | True | False | 49 | 61 | clean | 42/49/47/49/49/49 | 144 | 0/144 | 0.029650211334228516 | None | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 16} |
| partial+GDN TP1 | partial | 1 | True | False | 49 | 61 | clean | 39/49/46/49/49/49 | 144 | 0/144 | 0.029656410217285156 | None | {'rows': 16, 'same_tokens': False, 'bitwise_equal_rows': 4} |
| strict TP1 | strict | 1 | True | True | None | 0 | clean | None | None | None | None | None | None |
| strict+GDN TP1 | strict | 1 | True | True | None | 0 | clean | None | None | None | None | None | None |
| observe TP2 | observe | 2 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.03048253059387207 | True | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 0} |
| partial+GDN TP2 | partial | 2 | True | False | 49 | 61 | clean | 45/49/49/49/49/49 | 144 | 0/144 | 0.02981281280517578 | True | {'rows': 16, 'same_tokens': False, 'bitwise_equal_rows': 0} |
| strict+GDN TP2 | strict | 2 | True | True | None | 0 | clean | None | None | None | None | None | None |
