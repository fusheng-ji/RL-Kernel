# H100 results: #1163 candidate det_gemm fix `ca997badf` (Nemotron dense TP invariance, TP world 4), 2026-12-17

- Code: `ca997badf30c4b2d7a2707ea130b30d9439b178a` (parent `e65cabf4a`; only `csrc/cuda/gemm/det_gemm_kernel.cu`, +4/-4), a fresh clean
  worktree with no earlier `_C`. Tree clean before, after the build and after the arms.
- GPUs: 4 x NVIDIA H100, driver 580.178.04; one node (node-a), all four GPUs idle at start. Env: torch 2.13.0+cu130, Triton 3.7.1.
- Build: `KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=48 python setup.py build_ext --inplace`, rc 0, 107 s; `_C` = the freshly built
  `<PATH>/rl_engine/_C.cpython-312-x86_64-linux-gnu.so` inside the checkout, built with `KERNEL_ALIGN_DET_GEMM_SM90=1`.
- Before each arm: `unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT`.

| Arm | Settings | `det_gemm_backend_id()` | Result |
|---|---|---|---|
| 1 | `RL_NEMOTRON_TP_WORLD=4`, pytest with `-x` | `rlkernel.det_gemm.sm90.v1` (not used: Triton strict GEMM) | **1 passed** (130.5 s), 12 progress lines |
| 2 | `+ RL_NEMOTRON_TP_GEMM=det_gemm RL_KERNEL_DET_GEMM_BACKEND=sm90`, no `-x` | `rlkernel.det_gemm.sm90.v1` | **1 failed** (50.0 s): `not bitwise equal`, no illegal memory access |
| 3 | `+ RL_NEMOTRON_TP_GEMM=det_gemm RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`, no `-x` | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | **1 failed** (48.3 s): `not bitwise equal`, no illegal memory access |

Arms 2 and 3: the tp=1, T=1 lm_head no longer crashes (`tp=1 T=1 dense OK, lm_head OK`); all four tp=1 points (T=1, 5, 32, 130) are OK
(dense and lm_head). The first tp=2 point fails; the test is one function and stops at its first assertion, so the later tp=2 / tp=4 points
did not run. Failure lines (both arms, two ranks each):

```
AssertionError: routed_expert_down T=1 tp=2 dx: not bitwise equal, 638/928 differ, max abs 9.375e-02
AssertionError: routed_expert_down T=1 tp=2 dx: not bitwise equal, 649/928 differ, max abs 6.250e-02
```

All three arms ran; nothing changed, nothing rerun.
