# H100 results: RFC #954 row 03, Qwen3.8-27B framework support gate (handoff `12be80c16`, code `5a108863c`), 2026-12-17

- **build**: CPU step on node-a (32 cores, 64 GB; compute node has network), `SCRATCH` on the node-local disk (removed after), no token:
  `verified 55 blobs for 61 layers`, rc 0, 11.5 min (`build.log`). One start-up rerun: the first attempt could not create its scratch
  directory and stopped before `run.sh` began (`attempt1/`, `REASON.txt`); nothing had been downloaded.
- **gate**: README `run.sh <RLK> <WORK> gate` (one 1-GPU container step of the image on node-a, 64 GB, job name `exp`), about 12.5 min,
  **`gate status=0`**. Nothing installed. Local commit only (the coordinator said not to push from here).

```
== versions rc=0
== imports rc=0
OK   vime_plugins.models.qwen3_5 get_qwen3_5_spec
OK   vime_plugins.models.qwen3_5_native Qwen3_5NativeAttention
OK   vime.backends.megatron_utils.hf_to_megatron qwen3_5_hf_tensor
OK   vime.backends.megatron_utils.megatron_to_hf.qwen3_5 convert_qwen3_5_to_hf
OK   megatron.core.ssm.gated_delta_net.gdn GatedDeltaNet
OK   fla.ops.gated_delta_rule chunk_gated_delta_rule
OK   transformers.models.qwen3_5.modeling_qwen3_5 Qwen3_5ForConditionalGeneration
OK   vllm.model_executor.models.qwen3_5 Qwen3_5ForConditionalGeneration
OK   vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn QwenGatedDeltaNetAttention
OK   vllm.distributed.weight_transfer.nccl_engine 
== vime_converters rc=0
================== 60 passed, 6 warnings in 73.14s (0:01:13) ===================
== output_gate rc=0
50 passed, 28 warnings in 26.74s
== gdn_decode rc=0
4 passed, 42 warnings in 92.39s (0:01:32)
== gdn_module rc=0
27 passed, 1 skipped, 111 deselected, 80 warnings in 209.97s (0:03:29)
== tiny_a rc=0
== tiny_b rc=0
== rollout rc=0
SMOKE rollout 0 tokens 8 finite True
SMOKE logprob 0 [-12.5859, -12.5217, -12.3573, -12.2295]
SMOKE sampling_mask 0 rows 8 logprobs_aligned True
SMOKE rollout 1 tokens 8 finite True
SMOKE logprob 1 [-11.7082, -12.1978, -12.2032, -12.1111]
SMOKE sampling_mask 1 rows 8 logprobs_aligned True
SMOKE reload_weights changed_logprobs [True, True]
SMOKE reload_weights restored_bits [True, True]
gate status=0
```

GDN prefill kernel named in `out/rollout.log`: **FlashInfer GDN prefill** (`Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`,
JIT-compiled). Image and checkpoint files are not committed; `vime.sqsh` is kept on the cluster.
