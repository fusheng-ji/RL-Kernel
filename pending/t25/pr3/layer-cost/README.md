# #872 task 25, PR 3/4: strict MoE layer cost on H100

- `h100-strict-layer-cost.png`, two panels:
  - left: forward ms of one layer, the strict layer vs vLLM's `fused_topk` + `fused_experts` plus the BF16 router,
    both in the contract env;
  - right: how the strict forward splits into router / route / experts / combine.
  Source: `h100/l1-contract.json`.
- `h100/`: a copy of `results/` from `handoff/h100-rfc872-t25-layer-cost-results-20261210` (`3f6016256`). Code:
  `a562a2537`, whose `rl_engine` tree equals PR 3/4's (and #1080's); the script is `scripts/bench_strict_moe_layer.py`.
  - L1 (`l1-contract.*`), contract env: strict, vLLM and torch arms.
  - L2 (`l2-default.*`), default env: vLLM and torch arms only.
  - Setup: one H100, torch 2.10+cu129, vLLM 0.19.1; Qwen3-30B-A3B layer shape (H 2048, F 768, E 128, top-8), BF16;
    1 / 64 / 1K / 8K / 32K tokens.
- The `torch` arm is a naive per-expert loop, kept as a floor, not as a baseline to beat.
- vLLM used its default Triton MoE config (it logs that no tuned config exists for this shape on H100).
