# #872 task 25, PR 4/4: Megatron strict MoE binding with Miles R3

- `h100/H2/`: a copy of `results/H2/` from `handoff/h100-rfc872-t25-router-fix-results-20261210` (code
  `0661f451c`; its `rl_engine`, `tests` and `scripts` trees equal this PR's). H2 is the Miles image (torch 2.14+cu130,
  Megatron-core 0.19, TE 2.17).
  - `tests.txt`: 84 passed, 1 skipped (the vLLM test; no vLLM in the image);
  - `m1-megatron.json`: real MoELayer, TEGroupedMLP and SequentialMLP, all checks true, Miles record / replay;
  - `m2-no-contract.*`: refused without `CUBLAS_WORKSPACE_CONFIG` / `CUBLASLT_WORKSPACE_SIZE` (exit 1 expected);
  - `digest.log`: strict-layer digests equal to the vLLM env's (`h100/H1-digest/digest.json`) at 1 / 7 / 64 / 256 /
    1,024 tokens, 8/8 each.
- `h100/RESULTS.md`: the H100 summary for both envs.
- `b200/`: the B200 dry run of the same trees in the Miles image: T0 80 passed, 5 skipped; the SM90-only steps refuse
  off Hopper, as designed.
- `b200-miles-r3/`: an earlier B200 run of the binding with Miles' real `routing_replay_manager`, router in dry-run
  mode: both expert classes pass.
