# #872 task 25, 5/5: strict vLLM MoE route to vLLM's routed-experts capturer, evidence

Model: Marco-Nano-Instruct (qwen3_moe, hidden 1024, 28 MoE layers, 232 experts, top-8, expert FFN 384), unless noted.
The tested `rl_engine`, `tests` and `scripts` trees equal the PR head's (`79fda6a0`, `6c168c25`, `7701d7b0`).

| Check | Pass condition | H100 (SM90 contract) | B200 (router dry run) |
|---|---|---|---|
| RL-Kernel tests | as gated | 104 passed, 1 skipped (Miles) | 100 passed, 5 skipped (4 SM90-only, 1 Miles) |
| AReaL R3 tests (patch) | all pass | 97 passed | 97 passed |
| L: strict layer row invariance, 16..8,192 rows | 0 rows differ, random weights + layers 0 and 27 | 0 / 0 / 0 | 0 / 0 / 0 (dry-run router) |
| SN: AReaL vLLM server, native MoE | S1-S5 ok | pass | pass |
| SS: AReaL vLLM server, strict MoE | S1-S5 ok, every model-building process bound 28, capture 28 | pass, 2 servers x 28/28 | pass, 2 servers x 28/28 |
| H2 eager: returned routes | shape [prompt+gen-1, 28, 8], ids distinct, equal to strict ids recomputed per layer | 4 requests, 28/28 layers equal; recompute bitwise 28/28 | same |
| H2 compiled (torch.compile + CUDA graphs) | shape and ids ok | 4 requests ok | same |
| H3X: AReaL GRPO, vLLM R3, 2 x 4 H100 | see below | both arms pass | not run (no Transformer Engine in the B200 env) |

vLLM 0.30 (B200, tiny 2-layer model, commit 7028c28a2; a324ba3fa only changes how the check script reads the shape):
eager and compiled pass; routes come back as uint8 [prompt+gen-1, 2, 4], equal to the strict ids per layer. 44 passed,
4 skipped.

H3X, per arm (native MoE / strict MoE on both sides), 4 synchronous GRPO steps of 8 prompts x 4 samples:

| Gate | native | strict |
|---|---|---|
| steps committed | 4 / 4 | 4 / 4 |
| replay_fraction_active, every step and micro-batch | 1.0 | 1.0 |
| skip_fraction_active / invalid samples | 0 / 0 | 0 / 0 |
| layers replayed, row mismatch | 28, 0 | 28, 0 |
| strict bound: vLLM servers (layers) / Megatron ranks (layers) | none (gated) | 4 x 28 / 4 x 14 (PP2) |
| Recorded: mean rollout/train logp abs diff per step | 0.0087, 0.0104, 0.0066, 0.0064 | 0.0073, 0.0089, 0.0069, 0.0063 |
| Recorded: task_reward per step | 0.875, 0.844, 0.875, 1.0 | 0.906, 0.875, 0.875, 0.969 |

Ray: 2 nodes, each cpu 32, gpu 4, memory 288 GiB, object store 16 GiB; rollout on one node, Megatron on the other.

Files: `h100/` (H1, H2, H3X), `b200/` (H1, H2), `b200-vllm030/` (vLLM 0.30 check). The verdict files also record
`agreement` (native 0.726, strict 0.834). It compares the replayed ids with a different router in each arm (FP32 top-k
in native, the strict router in strict), so the two values are not comparable and are not an improvement claim.
