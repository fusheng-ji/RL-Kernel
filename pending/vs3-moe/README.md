# Vidu S3 rows 18-20 (strict MoE router, fixed-order combine, grouped GELU GEMM): evidence

Code: PR head `41c8afa92`. `<RLK>` = the source tree at that commit.

- `charts/`: the three charts in the PR body (B200).
- `b200/gates/`: `row18.json`, `row19.json`, `row20.json` from `benchmarks/vidu_s3/row{18,19,20}_gate.py --checkpoint <weights>` (the `.log` files are the same JSON on stdout), `rc.txt`, `snap.txt` (commit, clean tree), `c_ext.txt` (`_C` built in that tree). `xcheck_moe.json` is the released-model cross-check (out-of-repo script; it imports the released source). Summary statistics only; in `row18.json` the real-weight `margin_quantiles` are redacted.
- `b200/pytest/`: `pytest.log` (207 passed, 4 skipped), `gpus.txt`, `snap.txt`, `c_ext.txt`.
- `b200/probes/`: standalone B200 probes on random / constructed inputs (no weights). `probe.json`: torch `topk` tie order, CUDA `sum(-1)` order over `[T, 8]`, combine double-rounding counterexample (`dr_released`). `probe3_gelu.json`: extract (GELU / erf fields) of a probe comparing Triton libdevice `erf` / GELU with ATen.
- `h100/`: rows 18, 19, 20 from the public H100 results commit `e89f67d7d` (`results/s1-r1/`, handoff `f43e3ff7e`, no weights), with `verdict.txt`, `rc.txt`, `env.txt` of that stage and `s0_verdict.txt` (pytest).
