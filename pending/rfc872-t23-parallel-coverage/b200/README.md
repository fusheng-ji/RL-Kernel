B200 collective checks for RFC #872 task 23 (1x8 B200, test tree = feat/areal-t23-parallel-coverage at e3ba62727; the same test files after the rebase onto #936).
- item1: tests/distributed/collectives/test_deterministic_all_reduce.py::test_deterministic_all_reduce_cross_tp_cuda: 1 passed
- item2: test_heterogeneous_tp_reduction_order.py::test_nccl_training_and_rollout_tp_pairs_agree_bitwise: 1 passed
- item2b: the whole test_heterogeneous_tp_reduction_order.py: 21 passed
- item3: tests/distributed/tp/test_qwen_ffn_topology.py: 4 skipped (FFN support gate is ROCm-only)
Paths, user, node and job ids are redacted (<WORK>, <HOME>, <USER>, <NODE>, <JOB>).
