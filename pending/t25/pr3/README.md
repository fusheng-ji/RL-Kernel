# #872 task 25, PR 3/4: strict MoE layer, vLLM binding, fixed-chunk FP32 router

- `h100-router-cost-ms.png`: H100 (torch 2.10+cu129, contract env) FP32 router projection at 8,192 rows: plain `mm`
  vs the fixed-chunk router, 5 shapes. From the router run (`handoff/h100-rfc872-t25-router-results-20261210`).
- `h100/`: a copy of `results/H1/` and `results/RESULTS.md` from
  `handoff/h100-rfc872-t25-router-fix-results-20261210` (code: `0661f451c`, whose `rl_engine`, `tests` and
  `scripts` trees contain this PR's files unchanged). H1 is the vLLM env (torch 2.10+cu129, vLLM 0.19.1). That env
  also has Megatron, so T0 ran 4/4's tests too: 84 passed, 1 skipped (the Miles test).
  - `tests.txt`: T0; `p1-eager.json`: vLLM eager, 2 layers x 16 engine calls recomputed bitwise;
    `p2-compiled.json`: compiled + CUDA graphs, bound and generating; `digest.json`: strict-layer digests.
- `b200/`: the B200 dry run of the same trees (torch 2.13+cu130): T0 43 passed, 4 skipped (SM90 layer tests); the
  SM90-only steps (D, P1, P2) refuse off Hopper, as designed.
- `b200-engine/`: an earlier B200 run of the vLLM 0.30 binding with the router in dry-run mode
  (`router_contract: dry_run_unvalidated`): eager and compiled bound, generating, eager recompute bitwise.
