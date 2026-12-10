# #872 task 25, PR 1/4: cached cuBLASLt det_gemm path with its own handle

- `h100-det-gemm-us-per-call.png`: H100 (torch 2.10+cu129, contract env) wall µs per call. Median of 10 shapes, per
  path and op, from `h100/h100-o1-{fwd,dgrad,wgrad}.json`.
- `h100/`: copies of `results/O1/bench-*.json` from `handoff/h100-rfc872-t25-p4-results-20261209`. Code
  `1b414ab0b` (on `handoff/h100-rfc872-t25-p4-20261209`); its det_gemm files equal PR 1/4's head.
- `b200-own-handle/`: B200 standalone timing of the old cached op (torch handle and workspace per call) vs the new
  one (own handle and workspace) vs `torch.mm`. torch 2.11+cu128 and 2.13+cu130, contract env and default env.
  Each row has `bits_equal_torch_mm` (old, new, new on a side stream) and µs per call `[wall, host]`.
- `b200-tests/`: `tests/backends/cuda/test_det_gemm_cublaslt_cached.py` and
  `test_det_gemm_dispatch_overhead.py`, 3 runs each in the contract env and the default env (56 passed, 2 skipped:
  the SM90-only `det` paths).
