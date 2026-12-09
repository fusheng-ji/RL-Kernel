# H3 grid base GEMMs on quack on SM90 (RFC #420 `cuda_perf_closeout`)

Evidence for the PR that adds `(9, 0)` to `base_gemm.AUTO_CAPABILITIES` (commit `f9ff5b920`, on #1060's `a1bbc2876`).
Paths, users, hosts, clusters and job ids are redacted.

- `h100/`: the H100 run, 1 x 4 H100 on one node, tree `1196b3409` with `RL_KERNEL_H3_BASE_GEMM=quack`
  (what `auto` resolves to on SM90 with this PR). `SUMMARY.md` is the run's own summary; `times.txt` the stage times.
  - `Q0/`: environment (torch, Triton, quack, cutlass-dsl versions; GPU capability; backend).
  - `Q1/`: `test_h3_base_gemm.py` with the `(9, 0)` plugin (`pytest.txt`) and the shape check (`shapes.jsonl`:
    336 cases at the 768p row counts, the last line is the summary).
  - `Q2/`: the TP4 forward profile, `triton/` and `quack/` (`report.json` has the kernel names and times).
  - `Q3/`: the 768p rollout (`engine.json`) and its one-GPU replay (`canonical.json`); `Q3-calls-sha256.txt`.
  - `Q4/`: the generation benchmark (`p6-gen-q4quack/summary.txt`, per-arm `gen_bench.json`).
  - `Q5/`: the 4-GPU parallel suites (`tests.txt`).
- `b200/tests/`: `test_h3_base_gemm.py` and `test_h3_lora_gemm_fast.py` on 1 x B200. The job's `commits.txt` shows
  `a1bbc2876` because it ran on the working tree before the commit; `diff-stat.txt` is that tree's diff, which is
  `f9ff5b920`'s (same 4 files, +28 / -23). `backend.txt`: capability, `AUTO_CAPABILITIES`, the resolved backend.
- `tools/h100-handoff/`: the run book (`README.md`), the pytest plugin and the shape check used on H100.
- `h100-auto/`: #1064's head `f9ff5b920` itself on 1 x 4 H100 with `RL_KERNEL_H3_BASE_GEMM` unset (run book
  `tools/h100-handoff/README-auto.md`): `A0/` build and the backend `auto` picks (`quack`), `A1/` the unmodified
  `test_h3_base_gemm.py`, `A2/` the TP4 forward profile, `A3/` the 768p rollout and its one-GPU replay
  (`A3-calls-sha256.txt`).

The Triton baseline of the generation table (768p 48.85 s, G6 2.96 s, same node) is #1060's H100 round 1:
`pending/h3-grid-staged-rs/h100/rounds/` @ `dcc0a1055`.
