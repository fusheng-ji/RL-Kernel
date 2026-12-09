# INK-56 strict Inkling 2 Mini model: B200 evidence for PR head `258306da1`

One B200, nothing else on the GPU, inside the Miles image (`P0/env.txt`: Python 3.12.16, torch 2.14.1+cu130, CUDA 13.0,
Triton 3.8.0, B200 cc 10.0). The source tree is `git archive 258306da1` plus the stage scripts of the H100 runbook, so the
stage logs print an empty `tree=`.

| Folder | Content |
| --- | --- |
| `P0/` | toolchain, GPU, checkpoint sha256 (identical to the recorded list) |
| `P1/` | `tests/models/inkling2/test_strict_model.py` for `ARITH=v1/v2/v3` (`-k "not deterministic"`) and the determinism tests |
| `P2-v1/`, `P2-v2/`, `P2-v3/` | real weights, `scripts/inkling2_strict_p1_check.py`: `report.json`, `gate.txt` (14 gates, ALL_PASS), INK-59 `export.json`, INK-33 `trace.json`, logs |
| `P3-v1/`, `P3-v2/`, `P3-v3/` | `vs_b200_reference.json`: this head's export vs the B200 reference export recorded on the pre-merge code (300 / 300 logprobs bitwise equal, no route or visit hash differing) |
| `grads/` | sha256 of each of the 670 weight gradients (`forward_full` over 3 documents, 1,500 tokens, `logprob.sum().backward()`, two runs): `pr-head-*` at this head, `pre-merge-*` on the code before #962's `torch._grouped_mm` reuse (Triton MoE and dense GEMM for every part). All 670 equal for `v2` and `v3`; the `env` field differs only because that run selected the Triton paths by environment variables |
| `tests/` | dependency and kernel-id tests re-run on this tree |
| `h100/` | H100 rerun at this head (handoff `cc5d52233`, results branch `handoff/h100-ink56-strict-results-20261208` at `f8a69b660`, TAG `r3`), copied without `not-green-attempts/`: P0, P1, P2 `v1`/`v2`/`v3` (14 gates each, ALL_PASS), P3 (H100 vs B200, information only), P3h (300 / 300 logprob bits equal to the 12-05 H100 run, no route or visit hash differing); `h100/SUMMARY.md` has the details |
