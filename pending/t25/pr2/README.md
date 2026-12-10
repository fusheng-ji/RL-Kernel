# #872 task 25, PR 2/4: MoE contracts, G7 probe, grouped expert GEMM

- `expert-mlp-fwd-bwd-ms.png`: expert MLP forward + backward, in ms, for one MoE layer (H 2048, F 768, E 128,
  top-8). Grouped vs the per-expert det loop (D11) vs the per-expert `torch.mm` loop. H100 from `h100/`, B200 from
  `b200-bench/`.
- `h100/h100-p3b-h4.json`: a copy of `results/H4/bench.json` from
  `handoff/h100-rfc872-t25-p3b-results-20261209`. Code `508737a2a` (on `handoff/h100-rfc872-t25-p3b-20261209`); its
  files equal PR 2/4's head. Bit digests (`*_bits`) are equal across paths at every token count.
- `b200-probe/`: B200 (torch 2.13+cu130) G7 probe:
  - `grouped.json`: grouped experts, gated;
  - `torch.json`: the torch loop;
  - `splitk.json`: the split-K negative control, which must fail row invariance;
  - `bench.json`: the cost table;
  - `tests.txt`: 17 passed.
- `b200-bench/bench.json`: B200 expert MLP timing and digests, the source for the chart.
