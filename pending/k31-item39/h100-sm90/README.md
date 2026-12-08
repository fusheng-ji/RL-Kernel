# K3.1 item 39 on H100 (SM90)

One H100 (SM90) and one node of 4 H100, in the Miles Kimi-K3.1 image (`radixark/miles:kimi-k31`: torch 2.14.1+cu130,
Triton 3.8.0, Transformer Engine 2.17.0+miles, fla 0.5.2, Megatron-Core 0.19.0+eb547f33e), Miles `e48b55133a`.
Code under test: `7f503b458` (PR #1003 head, `ARITH=v3`). The run's checkout was the handoff commit `2aa65915d`,
which adds only the runbook; `identity.json` records that the code trees equal `7f503b458`'s.

- `k31-39-g1-r1/`: `scripts/run_kimi_k31_miles_megatron_gates.sh` on 1 H100: 58 GPU tests, the logprob-path
  probe, 17 fixture arms (4L at 64 experts and 3072 + 1024 tokens; 13L at 16 experts and 768 + 256 tokens, set by
  `EXPERTS13` / `SEQLENS13` to fit 80 GB), the gated-norm latency bench, readbacks and comparisons.
  `summary.txt` ends with `K31_39_G1_PASS`.
- `k31-39-g2-r1/`: `rl_engine.validation.kimi_k31.score_centering_tp_check` at TP2 and TP4 on 4 H100 of one node.
  `summary.txt` ends with `K31_39_G2_PASS`.

`logp_paths_probe.json`, `tp2.json` and `tp4.json` hold captured stdout: RL-Kernel's import log lines come first,
the JSON object starts at the first `{`.
