# H100: Nemotron dense TP invariance, TP world 4 on one 4 x H100 node (2026-12-16)

Checkout `e65cabf4aae46d161fe33f25be1afee18c8944eb` (`head.txt`), clean before, after the build and after the arms
(`status-*.txt` empty). One whole node (node-a), 4 x NVIDIA H100, driver 580.178.04 (`nvidia-smi.txt`), python 3.12.15,
torch 2.13.0+cu130, Triton 3.7.1 (`env.txt`). All 4 GPUs at 0 MiB before the run (`gpu-mem-before.txt`).

`_C` built in place with `KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=48 python setup.py build_ext --inplace`, rc 0, 109 s
(`build-cmd.txt`, `build.log`); the loaded `_C` is the one inside the checkout (`c-file.txt`).
Each arm: `unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT`, then
`python -m pytest -q -p no:cacheprovider -rs -s tests/distributed/tp/test_nemotron_dense_tp_invariance.py` (arm 1 with `-x`).

| arm | environment | `det_gemm_backend_id()` | result |
|---|---|---|---|
| 1 | `RL_NEMOTRON_TP_WORLD=4` | `rlkernel.det_gemm.sm90.v1` | **1 passed** in 244.95 s; 12 progress lines, tp 1/2/4 x T 1/5/32/130 all `dense OK, lm_head OK` |
| 2 | `RL_NEMOTRON_TP_WORLD=4 RL_NEMOTRON_TP_GEMM=det_gemm RL_KERNEL_DET_GEMM_BACKEND=sm90` | `rlkernel.det_gemm.sm90.v1` | **1 failed** in 23.69 s |
| 3 | `RL_NEMOTRON_TP_WORLD=4 RL_NEMOTRON_TP_GEMM=det_gemm RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1` | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | **1 failed** in 23.41 s |

Arms 2 and 3 fail the same way in `test_nemotron_dense_layers_tp_invariant_cuda`, in the first (tp, T) = (1, 1)
iteration: no `[tp_invariance]` progress line is printed (the line is printed only after lm_head), so the row,
column, mlp_chain and embedding cases of tp=1 T=1 returned and the failure is in `_lm_head_case`:

```
_worker -> _lm_head_case(t, tp, rank, group, coll, device)   test line 296
_lm_head_case: logp, lse = op(                                test line 248
vocab_parallel_logp.py:648 __call__ -> :669 apply -> :745 _apply: active_mask = torch.tensor(
torch.AcceleratorError: CUDA error: an illegal memory access was encountered
```

CUDA reports the error asynchronously, so line 745 need not be the faulting kernel (not rerun with
`CUDA_LAUNCH_BLOCKING=1` here). Full tracebacks: `arm2.log`, `arm3.log`. Arm order and times: `steps.txt`.
Placeholders: `<RLK>` = the checkout, `<OUT>` = the output folder, `<ENV>` = the Python environment, `<CUDA13>` = the CUDA 13.0 toolkit, `<PATH>` = any other local path.
