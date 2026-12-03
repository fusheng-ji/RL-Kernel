| run | mode | tp | pass | refused | forwards | sites | readback | shadow_q_k_gate | capture_rows | capture_eq_sglang | capture_max_abs_diff | capture_tp_ranks_identical | batch_vs_single |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tp1-observe-image-sglang | observe | 1 | True | True | None | 0 | clean | None | None | None | None | None | None |
| tp1-observe-nooverlap | observe | 1 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.029645442962646484 | None | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 16} |
| tp1-observe-noradix | observe | 1 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.029645442962646484 | None | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 16} |
| tp1-observe-splitproj | observe | 1 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.029650211334228516 | None | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 16} |
| tp1-observe | observe | 1 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.029650211334228516 | None | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 16} |
| tp1-partial-gdn-nooverlap | partial | 1 | True | False | 49 | 61 | clean | None | 144 | 0/144 | 0.029656410217285156 | None | {'rows': 16, 'same_tokens': False, 'bitwise_equal_rows': 4} |
| tp1-partial-gdn | partial | 1 | True | False | 49 | 61 | clean | 39/49/46/49/49/49 | 144 | 0/144 | 0.029656410217285156 | None | {'rows': 16, 'same_tokens': False, 'bitwise_equal_rows': 4} |
| tp1-partial | partial | 1 | True | False | 49 | 61 | clean | 42/49/47/49/49/49 | 144 | 0/144 | 0.029650211334228516 | None | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 16} |
| tp1-strict-gdn | strict | 1 | True | True | None | 0 | clean | None | None | None | None | None | None |
| tp1-strict | strict | 1 | True | True | None | 0 | clean | None | None | None | None | None | None |
| tp2-observe-nooverlap | observe | 2 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.030384540557861328 | True | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 0} |
| tp2-observe-noradix | observe | 2 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.030384540557861328 | True | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 0} |
| tp2-observe-splitproj | observe | 2 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.03048253059387207 | True | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 0} |
| tp2-observe | observe | 2 | True | False | 49 | 59 | clean | None | 144 | 0/144 | 0.03048253059387207 | True | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 0} |
| tp2-partial-gdn-nooverlap | partial | 2 | True | False | 49 | 61 | clean | None | 144 | 0/144 | 0.02981281280517578 | True | {'rows': 16, 'same_tokens': False, 'bitwise_equal_rows': 0} |
| tp2-partial-gdn | partial | 2 | True | False | 49 | 61 | clean | 45/49/49/49/49/49 | 144 | 0/144 | 0.02981281280517578 | True | {'rows': 16, 'same_tokens': False, 'bitwise_equal_rows': 0} |
| tp2-partial | partial | 2 | True | False | 49 | 61 | clean | 47/49/49/49/49/49 | 144 | 0/144 | 0.03048253059387207 | True | {'rows': 16, 'same_tokens': True, 'bitwise_equal_rows': 0} |
| tp2-strict-gdn | strict | 2 | True | True | None | 0 | clean | None | None | None | None | None | None |
| tp2-strict | strict | 2 | True | True | None | 0 | clean | None | None | None | None | None | None |
