# RFC #428 baseline A on H100: Qwen3-Next stock train-rollout logprob gap

Hardware: one node, 4 × H100 (driver 580.178.04), exclusive. Code: `local/stock-gap` at `f763746cb2827eb27351faec59b3c5a5f5909ff4`, built from the bundle on top of `de517036`.

Versions (from `C/gap/report.json`): torch 2.13.0+cu130, vllm 0.30.0, flashinfer-python 0.6.18.post1, triton 3.7.1, transformer-engine 2.18.0, megatron-core 0.16.0rc0, vime 0.3.0.

## Steps

| Step | rc | Duration | Notes |
|---|---:|---:|---|
| A. build | 0 | 1 min 33 s | `_C` = `<SRC>/rl_engine/_C.cpython-312-x86_64-linux-gnu.so` |
| B. chain `--until l2` | 0 | 80 min 41 s | preflight, layers and l2 all `passed`; each run has `source_commit` `f763746c…` |
| C. stock-gap | 0 | 33 min 03 s | first attempt, no hang; **"file not found" gate: 4 matches (vLLM default-MoE-config warning). See `GATE-NOTE.md`** |

The times are in `times.txt`, in UTC.

## Pooled mean |Δ logprob| (`abs_delta.mean`)

| Pair | H100 synthetic | H100 GSM8K | B200 synthetic | B200 GSM8K |
|---|---:|---:|---:|---:|
| stock rollout, run to run (common prefix)* | 0.0355 | 0.0059 | 0.0036 | 0.0038 |
| vLLM decode vs its own prefill | 0.0380 | 0.0126 | 0.0383 | 0.0128 |
| stock rollout vs stock training | 0.0402 | 0.0132 | 0.0421 | 0.0136 |
| stock rollout vs strict | 0.0400 | 0.0131 | 0.0416 | 0.0130 |
| stock training vs strict | 0.0337 | 0.0107 | 0.0352 | 0.0107 |

The four pair rows are `workloads.<name>.all.<pair>.abs_delta.mean`, over 41,472 synthetic tokens and 21,483 GSM8K tokens.

\* `report.json` has no pooled run-to-run value. We pooled it ourselves, weighted by common-prefix tokens. `GATE-NOTE.md` gives the formula, the value for each group and `pool_run_to_run.py`.

On H100 the synthetic run-to-run row is about 10 × B200's:
- `p512-b1` is identical in both runs.
- In `p512-b16`, 0 of 16 sequences are identical in both runs; in `p512-b64`, 0 of 64. Both have a common-prefix mean of about 0.041.
- In GSM8K, 25 of 64 sequences are identical in both runs.

The other four rows are within about 5 % of B200.
