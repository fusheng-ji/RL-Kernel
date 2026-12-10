# PR #548 refresh on current `main` (2026-12-10), 4 x B200

Two arms, same job script, one 4 x B200 node each, run at the same time:

- `base/`: previous PR head `c3fb9c6a`.
- `merge/`: `c54fe2fb`, the merge of `main` (`ea0528a8`) into `c3fb9c6a`.

Each arm builds `_C` in its own checkout (`c-file.txt`), then runs on 2 GPUs:

1. `RUN_TP_CUDA=1 pytest tests/integrations/common/test_tp_bitwise.py -k nccl` (`nccl-bitwise.log`);
2. `RUN_TP_CUDA=1 pytest tests/integrations/common/test_tp_scalar.py` (`tp-scalar.log`);
3. `RUN_TP_CUDA=1 pytest tests/integrations/common/test_ppo.py test_tp_bitwise.py test_tp_scalar.py tests/integrations/engines/train/ tests/validation/models/` (`suite-cuda.log`);
4. a fresh vLLM TP2 Qwen3-8B capture, HF score-only targets, and one trainer probe through
   `check_qwen3_fixed --probe` (Megatron FP32 actor, TP2) (`probe-megatron-fp32-actor-tp2/`).
   The capture and target tensors are deleted after the run; this probe is a smoke check, not qualification evidence.

`cpu-suite.log`: step 3 on CPU (`CUDA_VISIBLE_DEVICES=`).

| | `base` (`c3fb9c6a`) | `merge` (`c54fe2fb`) |
|---|---|---|
| NCCL bitwise | 3 passed | 3 passed |
| TP scalar over NCCL | 8 passed | 8 passed |
| CUDA suite | 208 passed, 1 skipped (Transformer Engine) | 208 passed, 1 skipped (Transformer Engine) |
| CPU suite | 200 passed, 9 skipped | 200 passed, 9 skipped |
| Qwen3-8B probe | `probe_complete`, 2 updates, loss -0.07735146582126617, grad norm 79.40065322648218, 66.06 GiB per rank | identical |
| tree after the run | clean | clean |

torch 2.9.1+cu130, megatron-core 0.15.3, DeepSpeed 0.19.7, vLLM 0.15.1. Paths, job and node names are redacted.
