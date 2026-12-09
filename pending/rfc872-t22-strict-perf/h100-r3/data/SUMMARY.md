# RFC #872 task 22, round 3 on H100: results (attempt 2)

Scripts: `h100-handoff/rfc872-t22-strict-perf-20261201/` of the fix tree (`4ff2ca316`); after tree `1cafdb26d`.
对应脚本是 `fd75891ba`：attempt 2 started before the handoff moved to `fd75891ba`, with the environment of reply 34 set by
hand, which is what `fd75891ba` puts into the scripts (equivalent).

## Allocation

One job, 2 nodes x 4 H100 94 GB (node-a, node-b), 92 CPUs per task, exclusive while this ran; actor node = head.
New `RR_OUT` for attempt 2; the first `RR_OUT` (attempt 1) is kept unchanged, its 0F is in `not-green/attempt1-0F/`.
Times in the logs are UTC.

## Deviations

- 0F 在 build 时加了 `KERNEL_ALIGN_DET_GEMM_SM90=1`，cuBLASLt 的两个启动变量只用在 0F；F/H 不变。
  Both trees were built with `KERNEL_ALIGN_DET_GEMM_SM90=1`; `CUBLAS_WORKSPACE_CONFIG=:16:8` and
  `CUBLASLT_WORKSPACE_SIZE=1` were exported only for `rr_gpu_checks_r3.sh`; before `rr_queue.sh F H` the driver checked that
  neither variable was set.
- Gate (owner decision): 0F stops the round only if a pytest file fails; failing fastpath rows are recorded and F/H run anyway.
  The three pytest files passed (`test-sm90-linear` 7 passed; `test-fast-path` 35 passed; `test-two-shot` 2 passed, 1 skipped).
  `rr_gpu_checks_r3.sh` exited 1 because of the fastpath probe (below), so `rr.log` shows `rr_gpu_checks_r3 exit=1`.
- 0F fastpath probe: 30/36 rows under the old rule (version counts must be equal). The 6 other rows are the staging rows
  (`qwen3_ffn_packed_inference_to_staging`, `version_delta [2, 1]`, `equal_op true`); they meet both checks of `028509079`'s
  rule: bitwise equal, and the version changed (delta >= 1 on both sides). Owner OK'd them. 0F was not rerun with `028509079`.
- The saved-tensor backward item of `028509079`'s rule was not run on H100 (the owner covered it on CPU).
- Attempt 1 (first `RR_OUT`): build without `KERNEL_ALIGN_DET_GEMM_SM90=1`, 0F without the cuBLASLt variables; fastpath
  12/36 and the round stopped at 0F (old gate). Its files are in `not-green/attempt1-0F/`, unchanged apart from redaction.

## build-check-r3.txt

```
fix tree: 4ff2ca316 (code = 60ff15493)
after tree: 1cafdb26d
fix vs after, code files changed:
 6 files changed, 238 insertions(+), 27 deletions(-)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
vllm 0.19.1
ninja: yes
fix build seconds: 144
after build seconds: 139
fix 4ff2ca316 _C sha256 78b35cadb7b94fe3 round1_fast_path True task22_python True task22_c_ext True review_fix True
after 1cafdb26d _C sha256 0dcef1e1420ef16e round1_fast_path True task22_python True task22_c_ext True review_fix False
BUILD OK
```

## Last lines of gpu-checks-r3/gpu-checks.log

```
after wrapper_plain_parameter [12.03, 12.04, 12.06]
after wrapper_vllm_weight [16.09, 16.19, 16.1]
after registered_op_vllm_weight [21.86, 21.97, 21.99]
after vllm weight takes fast path ['True']
fix per-layer host us [270.218027354632, 267.91081957829493, 265.5772081602158] median 267.91081957829493
fix dispatch {'add_rms_norm': {'custom_op': 24.9, 'wrapper': 19.26, 'saved_us': 5.64}, 'rms_norm_qk': {'custom_op': 16.68, 'wrapper': 12.3, 'saved_us': 4.38}, 'three_tensor_op_dispatch': {'custom_op': 7.09, 'wrapper': 2.16, 'saved_us': 4.94}}
fix wrapper_plain_parameter [13.17, 13.28, 13.07]
fix wrapper_vllm_weight [13.83, 14.0, 13.69]
fix registered_op_vllm_weight [21.63, 21.71, 21.62]
fix vllm weight takes fast path ['True']
gpu checks r3 rc=1
srun: error: node-a: task 0: Exited with exit code 1
```

## python3 rr_table.py "$RR_OUT/runs" (unchanged)

| run | verdict | arm | mode | fusion | actor node | steps | train_step | recompute_logp | step | rollout | update_weights | startup s | capture s | consistency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SA3-sync-strict-after-r3 | TRUSTED | rlkernel | sync |  | head | 10 | 6.438 | 2.627 | 25.68 | 13.85 | 1.93 | 456 | 17 | PASS, 0 mismatch |
| SF-sync-strict-fix | TRUSTED | rlkernel | sync |  | head | 10 | 6.463 | 2.629 | 25.37 | 13.51 | 1.92 | 583 | 18 | PASS, 0 mismatch |
| SN3-sync-native-fused-r3 | TRUSTED | native | sync | fused | head | 10 | 5.719 | 2.310 | 22.37 | 11.60 | 1.91 | 436 | 7 | REPORT_ONLY, 788730 of 1268371 differ |
| YA3-async-strict-after-r3 | TRUSTED | rlkernel | async |  | head | 10 | 6.447 | 3.001 | 20.64 | 7.12 | 3.09 | 453 | 17 | PASS, 0 same-mismatch |
| YF-async-strict-fix | TRUSTED | rlkernel | async |  | head | 10 | 6.393 | 2.804 | 20.51 | 7.25 | 3.07 | 453 | 18 | PASS, 0 same-mismatch |
| YN3-async-native-fused-r3 | TRUSTED | native | async | fused | head | 10 | 5.585 | 2.527 | 16.66 | 4.61 | 3.07 | 435 | 7 | REPORT_ONLY, 798879 of 1270108 differ |

Profiles (rank 0, actor version 3; GPU time of each range in seconds):

| run | call | device kernels | rope | attention | mlp | lm_head | det all_reduce |
|---|---|---:|---:|---:|---:|---:|---:|

Ratios of steady-state means (trusted runs only):

| pair | train_step | recompute_logp | step_seconds | rollout | update_weights |
|---|---|---:|---:|---:|---:|
| r3 sync: fix / after | 1.004x | 1.001x | 0.988x | 0.975x | 0.996x |
| r3 sync: fix / native fused | 1.130x | 1.138x | 1.134x | 1.164x | 1.005x |
| r3 sync: after / native fused | 1.126x | 1.137x | 1.148x | 1.194x | 1.009x |
| r3 async: fix / after | 0.992x | 0.934x | 0.994x | 1.018x | 0.995x |
| r3 async: fix / native fused | 1.145x | 1.110x | 1.231x | 1.573x | 1.002x |
| r3 async: after / native fused | 1.154x | 1.187x | 1.239x | 1.546x | 1.007x |

Fused-RoPE evidence (largest per-file line count = actor ranks seen; 4 expected):

- SN3-sync-native-fused-r3: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}
- YN3-async-native-fused-r3: {"patched": 4, "model_check": 4, "first_call_fused_thd": 4}
