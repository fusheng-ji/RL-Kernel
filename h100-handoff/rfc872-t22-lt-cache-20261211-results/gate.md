lane: PASS   L1: PASS

| scope | gate | pass | detail |
|---|---|---|---|
| lane | build | yes | build-check-lt.txt ends with BUILD OK |
| L1 | pytest #1070 (cached op, contract env) | yes | exit=0; 38 passed, 1 warning in 7.46s |
| lane | pytest T22 fast path + SM90 linear | yes | exit=0; 42 passed, 18 warnings in 8.37s |
| lane | N1 exit 0 | yes | exit=0 seconds=192 |
| lane | N1 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | N1 forced lengths | yes | all phases |
| lane | S1 exit 0 | yes | exit=0 seconds=321 |
| lane | S1 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | S1 forced lengths | yes | all phases |
| lane | S1 strict routes | yes | gemm route lines 1, lt_cache=on False (want False) |
| lane | S1 readback | yes | 10 files |
| lane | S1 cached op enabled in every worker = False | yes | per rank [False, False, False, False] |
| L1 | L1 exit 0 | yes | exit=0 seconds=301 |
| L1 | L1 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| L1 | L1 forced lengths | yes | all phases |
| L1 | L1 strict routes | yes | gemm route lines 1, lt_cache=on True (want True) |
| L1 | L1 readback | yes | 10 files |
| L1 | L1 cached op enabled in every worker = True | yes | per rank [True, True, True, True] |
| lane | S2 exit 0 | yes | exit=0 seconds=313 |
| lane | S2 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | S2 forced lengths | yes | all phases |
| lane | S2 strict routes | yes | gemm route lines 1, lt_cache=on False (want False) |
| lane | S2 readback | yes | 10 files |
| lane | S2 cached op enabled in every worker = False | yes | per rank [False, False, False, False] |
| lane | N2 exit 0 | yes | exit=0 seconds=185 |
| lane | N2 scheduler | yes | {"max_num_batched_tokens": 8192, "max_num_seqs": 128, "async_scheduling": true, "chunked_prefill": true} |
| lane | N2 forced lengths | yes | all phases |
| L1 | L1 capture used the cached op | yes | after init: plans [517, 517, 517, 517], workspaces [3, 3, 3, 3] (want >= 128 plans and >= 2 workspaces per rank) |
| L1 | L1 eager steps used the cached op | yes | cache hits during the timed phases per rank: [75267, 75267, 75267, 75267] |
| lane | S2 bits = S1 | yes | 0 of 192 requests differ, 28770 tokens |
| L1 | L1 bits = S1 | yes | 0 of 192 requests differ, 28770 tokens |
| info | N2 bits = N1 (native, not gated) | NO | 134 of 192 requests differ |
