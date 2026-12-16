# PR #548 step 6, report-only

**Mode: report-only.** Every verdict below is judged on the frozen bounds alone (max_abs per tensor). The explained-update rule proposed in `40221464` is not accepted by the reviewer; its result is the last column and changes no verdict. Unlike the PR's `qualify_candidate.sbatch`, this run did not stop at the first failure.

- commit: `c54fe2fbce4755918ee69c1df746a09ca2d181ef`
- acceptance.json sha256: `6b4d4fd9ae87d81f4546960d8036f031fae41db5139c4b663814fd720f0d4717`
- frozen-bound verdict: **FAIL** (complete: True); counts: {'FAIL': 15, 'PASS': 5}

| Run | Frozen-bound verdict | Train s | Peak GiB/rank | Compare s | Tensors over bound | Worst tensor (error / bound) | PR-head compare status | Explained-update rule (extra column) |
|---|---|---:|---:|---:|---:|---|---|---|
| megatron-fp32-actor-tp2 | PASS | 1230 | 66.1 | 2447 | 0 | `0/update/model.layers.8.input_layernorm.weight` (0.82) | passed | no tensor over its bound |
| megatron-fp32-actor-tp4 | FAIL | 1275 | 35.6 | 2483 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (2.29) | passed | 1 explained, 0 not explained, 0 rule n/a |
| megatron-fp32-critic-tp2 | FAIL | 1081 | 61.3 | 2297 | 5 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 3 explained, 0 not explained, 2 rule n/a |
| megatron-fp32-critic-tp4 | FAIL | 1087 | 33.1 | 2317 | 4 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 2 explained, 1 not explained, 1 rule n/a |
| megatron-bf16-actor-tp4 | FAIL | 1043 | 46.6 | 2475 | 1 | `0/loss` (1.36) | failed | 0 explained, 0 not explained, 1 rule n/a |
| megatron-bf16-critic-tp2 | PASS | 959 | 86.0 | 2249 | 0 | `0/gradient/model.layers.26.input_layernorm.weight` (0.59) | passed | no tensor over its bound |
| megatron-bf16-critic-tp4 | FAIL | 890 | 43.1 | 2281 | 2 | `0/gradient/model.layers.12.self_attn.k_norm.weight` (1.36) | failed | 0 explained, 0 not explained, 2 rule n/a |
| deepspeed-fp32-actor-tp2 | PASS | 1169 | 66.1 | 2492 | 0 | `0/update/model.layers.8.input_layernorm.weight` (0.82) | passed | no tensor over its bound |
| deepspeed-fp32-actor-tp4 | FAIL | 1148 | 35.6 | 2439 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (2.29) | passed | 1 explained, 0 not explained, 0 rule n/a |
| deepspeed-fp32-critic-tp2 | FAIL | 1085 | 61.3 | 2255 | 5 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 3 explained, 0 not explained, 2 rule n/a |
| deepspeed-fp32-critic-tp4 | FAIL | 1075 | 33.1 | 2292 | 4 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 2 explained, 1 not explained, 1 rule n/a |
| deepspeed-bf16-actor-tp4 | FAIL | 1001 | 53.7 | 2450 | 1 | `0/loss` (1.36) | failed | 0 explained, 0 not explained, 1 rule n/a |
| deepspeed-bf16-critic-tp4 | FAIL | 1016 | 49.6 | 2250 | 2 | `0/gradient/model.layers.12.self_attn.k_norm.weight` (1.36) | failed | 0 explained, 0 not explained, 2 rule n/a |
| megatron-fp32-actor-tp-comparison | FAIL | 2469 | - | 2469 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (1.59) | failed | 0 explained, 0 not explained, 1 rule n/a |
| megatron-fp32-critic-tp-comparison | FAIL | 2298 | - | 2298 | 6 | `0/update/model.layers.6.mlp.gate_proj.weight` (1.33) | failed | 0 explained, 0 not explained, 6 rule n/a |
| megatron-bf16-critic-tp-comparison | FAIL | 2234 | - | 2234 | 10 | `1/update/model.layers.0.input_layernorm.weight` (610.35) | failed | 0 explained, 0 not explained, 10 rule n/a |
| deepspeed-fp32-actor-tp-comparison | FAIL | 2482 | - | 2482 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (1.59) | failed | 0 explained, 0 not explained, 1 rule n/a |
| deepspeed-fp32-critic-tp-comparison | FAIL | 2242 | - | 2242 | 6 | `0/update/model.layers.6.mlp.gate_proj.weight` (1.33) | failed | 0 explained, 0 not explained, 6 rule n/a |
| megatron-tiny | PASS (rc 0) | 139 | - | - | - | - | - | - |
| deepspeed-tiny | PASS (rc 0) | 78 | - | - | - | - | - | - |

## Tensors over their frozen bound

- megatron-fp32-actor-tp4: `0/update/model.layers.17.post_attention_layernorm.weight` (rule: explained)
- megatron-fp32-critic-tp2: `0/update/model.layers.29.input_layernorm.weight` (rule: explained), `0/grad_norm` (rule: n/a), `0/loss` (rule: n/a), `0/update/model.layers.32.self_attn.k_norm.weight` (rule: explained), `1/update/model.layers.30.input_layernorm.weight` (rule: explained)
- megatron-fp32-critic-tp4: `0/update/model.layers.29.input_layernorm.weight` (rule: explained), `0/update/model.layers.6.mlp.gate_proj.weight` (rule: not explained), `0/grad_norm` (rule: n/a), `1/update/model.layers.26.input_layernorm.weight` (rule: explained)
- megatron-bf16-actor-tp4: `0/loss` (rule: n/a)
- megatron-bf16-critic-tp4: `0/gradient/model.layers.12.self_attn.k_norm.weight` (rule: n/a), `0/gradient/model.layers.32.input_layernorm.weight` (rule: n/a)
- deepspeed-fp32-actor-tp4: `0/update/model.layers.17.post_attention_layernorm.weight` (rule: explained)
- deepspeed-fp32-critic-tp2: `0/update/model.layers.29.input_layernorm.weight` (rule: explained), `0/grad_norm` (rule: n/a), `0/loss` (rule: n/a), `0/update/model.layers.32.self_attn.k_norm.weight` (rule: explained), `1/update/model.layers.30.input_layernorm.weight` (rule: explained)
- deepspeed-fp32-critic-tp4: `0/update/model.layers.29.input_layernorm.weight` (rule: explained), `0/update/model.layers.6.mlp.gate_proj.weight` (rule: not explained), `0/grad_norm` (rule: n/a), `1/update/model.layers.26.input_layernorm.weight` (rule: explained)
- deepspeed-bf16-actor-tp4: `0/loss` (rule: n/a)
- deepspeed-bf16-critic-tp4: `0/gradient/model.layers.12.self_attn.k_norm.weight` (rule: n/a), `0/gradient/model.layers.32.input_layernorm.weight` (rule: n/a)
- megatron-fp32-actor-tp-comparison: `0/update/model.layers.17.post_attention_layernorm.weight` (rule: n/a)
- megatron-fp32-critic-tp-comparison: `0/update/model.layers.6.mlp.gate_proj.weight` (rule: n/a), `0/update/model.layers.3.mlp.up_proj.weight` (rule: n/a), `0/update/model.layers.32.self_attn.k_norm.weight` (rule: n/a), `1/update/model.layers.26.input_layernorm.weight` (rule: n/a), `1/update/model.layers.30.input_layernorm.weight` (rule: n/a), `0/update/model.layers.6.self_attn.q_proj.weight` (rule: n/a)
- megatron-bf16-critic-tp-comparison: `1/update/model.layers.0.input_layernorm.weight` (rule: n/a), `0/update/model.layers.4.input_layernorm.weight` (rule: n/a), `1/update/model.layers.20.self_attn.k_norm.weight` (rule: n/a), `1/update/model.layers.6.post_attention_layernorm.weight` (rule: n/a), `1/update/model.layers.12.self_attn.k_norm.weight` (rule: n/a), `1/update/model.layers.4.input_layernorm.weight` (rule: n/a), `1/update/model.layers.3.post_attention_layernorm.weight` (rule: n/a), `0/gradient/model.layers.1.input_layernorm.weight` (rule: n/a), `0/gradient/model.layers.0.self_attn.k_norm.weight` (rule: n/a), `0/gradient/model.layers.32.input_layernorm.weight` (rule: n/a)
- deepspeed-fp32-actor-tp-comparison: `0/update/model.layers.17.post_attention_layernorm.weight` (rule: n/a)
- deepspeed-fp32-critic-tp-comparison: `0/update/model.layers.6.mlp.gate_proj.weight` (rule: n/a), `0/update/model.layers.3.mlp.up_proj.weight` (rule: n/a), `0/update/model.layers.32.self_attn.k_norm.weight` (rule: n/a), `1/update/model.layers.26.input_layernorm.weight` (rule: n/a), `1/update/model.layers.30.input_layernorm.weight` (rule: n/a), `0/update/model.layers.6.self_attn.q_proj.weight` (rule: n/a)
