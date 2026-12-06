# RFC #642 Task 46: SGLang rollout adapter for Qwen3.6-35B-A3B, evidence

Workload: a 4-layer slice of `Qwen/Qwen3.6-35B-A3B` (3 GDN layers + 1 full-attention layer, every
tensor verified against the pinned manifest; `model.safetensors` sha256 `c407f1df…`), SGLang
`sglang-miles` `297e54fd` in the miles image (torch 2.14.1+cu130, sglang-kernel 0.4.11), four
prompts × 16 greedy tokens: batch, prompt 0 alone, batch again (48 workload forwards).

| File | What |
| --- | --- |
| `coverage.png`, `coverage.md` | What ran per numerical family in each mode (B200; H100 has the same implementations in every run) |
| `batch-invariance.png`, `batch-invariance.md` | Request 0 alone vs in the batch, B200 vs H100 |
| `runs-b200-vs-h100.md`, `.json` | All 19 runs on both boards: forwards, readback, RoPE shadow, capture, batch invariance, rerun |
| `h100-round3-verdict.md`, `.json` | H100 round on the final adapter code: every must-hold item and the comparison with round 2 |
| `b200/` | The B200 run outputs (`runs/*/run.json`, `runs.md`, `fixture.json`, the per-request GDN trace) |

The H100 rounds are on the fork's results branch `handoff/h100-rfc642-sglang-results-20261202`:

- round 1, `results/T46` (commit `bfa34de51`): SGLang's SM90 default attention (FA3) is missing
  from the image's sglang-kernel, so no engine started;
- round 2, `results/T46r2` (`36c6ee7af`): Triton attention, all 19 runs pass;
- round 3, `results/T46r3` (`700400af3`): the final code, every must-hold item holds, no value
  differs from round 2.

Paths are replaced by `<FIX>` (the slice), `<SGL>` (the SGLang checkout), `<WORK>` and `<HOME>`.
