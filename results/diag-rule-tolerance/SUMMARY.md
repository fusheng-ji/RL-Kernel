# H100 results: PR #548 step 6 open item B, rule-tolerance diagnosis (handoff `ff56acb25`), 2026-12-17

CPU only (8 cores, 32 GB, no GPU, `CUDA_VISIBLE_DEVICES=""`) on node-a. `<src>` = the step-3 clean checkout at `c54fe2fb`
(`commit.txt`), the step-3 trainer environment, Qwen3-8B checkpoint, frozen reference and step-3 result directory. Tensors read only.

- Selftest (`selftest/selftest.log`): ends with `PASS` (39 s).
- `timeout 7200 bash run_diag.sh ...`: rc 0 in about 5 min; all 10 comparisons rc 0 (`*.rc`, `steps.txt`).
- `reproduces_explained_update`: true for every listed update tensor in all 10 comparisons.
- `matches_step6_record`: true for every tensor of the 6 candidate-vs-reference comparisons; the 4 TP2-vs-TP4 comparisons
  have no step-6 record (step 6 ran them without the rule), so the field is absent there.

Update tensors over 2 ulps (megatron and deepspeed give identical numbers):

| Comparison | Tensor | PR-head max ulps | elements > 2 ulps | max \|weight\| of those | K=2 | K=4 (max ratio) | K=8 |
|---|---|---|---|---|---|---|---|
| fp32-critic-tp4 vs ref | L6 `mlp.gate_proj` | 8.31 | 1160 | 1.51e-05 | fail | **pass (0.831)** | pass |
| critic TP2 vs TP4 | L6 `mlp.gate_proj` | 6.87 | 1088 | 2.81e-05 | fail | pass (0.732) | pass |
| critic TP2 vs TP4 | L3 `mlp.up_proj` | 7.32 | 1437 | 2.92e-05 | fail | pass (0.732) | pass |
| critic TP2 vs TP4 | L6 `self_attn.q_proj` | 5.83 | 489 | 1.51e-05 | pass | pass (0.583) | pass |

All other listed update tensors (layernorm / k_norm weights) already pass the PR-head rule (max <= 1.003 ulps, 0 elements over 2).
For the over-2-ulp elements, |update| / |weight| reaches 2.0 (max residual <= 3.8e-12).

Scalars in FP32 ulps (left minus right): critic vs ref: loss -5.0 / -3.5, grad_norm -5.27 / -4.28 (TP2 / TP4), clipped_norm
-0.44 / -0.35; critic TP2 vs TP4: loss 1.5, grad_norm 0.99, clipped_norm 0.1. Actor vs ref TP4: loss 18528, grad_norm -169,
clipped_norm -0.53 (step 1: grad_norm and clipped_norm -26378, loss 13.75); actor TP2 vs TP4: loss 4752, grad_norm -42.9, clipped_norm -0.26.
