# RFC #642 GDN round 2: SGLang `sglang-miles` 297e54fd rows

Both boards ran the same code and the same SGLang: tree `1a48beb2d` (#919's operators at `c7094a661`
plus the Qwen3.6 layer check), SGLang `297e54fd` as a source overlay in the miles image (torch
2.14.1+cu130, Triton 3.8.0). The runbook is the "Round 2" section of
`handoff/h100-rfc642-gdn-20261202` @ `255ecbd3f`.

- `b200/`: the B200 dry run, executed from that exact commit. `R2/round2.json` is the run's own survey output; it equals
  `round2/reference/b200-round2.json` on the handoff branch flag for flag.
- `h100/`: the H100 run (results branch `23cfc668e`). In `R2/verdict.json`, `all_must_hold` is true.

Each directory has `R0` (environment, heads, clean tree), `R1` (operator tests), `R2` (`round2.json`,
`verdict.json`, `figs/`), `job.log` and `binaries.sha256`, redacted.
