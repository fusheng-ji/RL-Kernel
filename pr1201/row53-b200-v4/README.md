# RFC #924 row 53: strict arithmetic v4 on the full checkpoint, B200 (PR #1201)

One strict-v4 arm of Miles' Kimi-K3.1 W4A16 LoRA recipe on the released 93-layer checkpoint, 4 × 8 B200, trainer TP4 PP4 CP1 EP8 (DP2), rollout TP32 EP32 attention-DP4, 2 rollouts and 1 weight update between them. The native and strict-v3 arms it is shown next to are the ones in `../row53-b200/`.

| File | Content |
|---|---|
| `tables/`, `charts/` | tables and chart, generated from the JSON files here and in `../row53-b200/` |
| `strict-v4-run.json` | `kimi-k31.comparison-run.v1` manifest |
| `strict-v4-perf.jsonl` (+ `.meta.json`) | `kimi-k31.perf-step.v1`, one record per step |
| `strict-v4-multiupdate-{report,checker,steps}.json` | #993's checker output and per-step policy digests and token counts |
| `native-multiupdate-report.json`, `strict-v3-multiupdate-report.json` | the same report for the two earlier arms |
| `native-vs-strict-v4-comparison.json` | #992 check of the native arm against this arm: **rejected**, the RL-Kernel revisions differ |

The raw per-token captures are not included.

## How to read it

- **Not a matched pair.** The native arm ran at `c6d6360fd`, this arm at `18b4d5a62`. That commit is not public. `9338dd182` on `k31/item53-ep-uneven` is the same code; four docstring lines differ.
- **Extra launch arguments.** This arm runs SGLang without CUDA graphs, offloads the trainer to node-local disk instead of host memory, and saves the rollout batches. The native arm does none of these.
- **Policy fields of the two earlier reports.** `ranks_agree`, `same_policy` and `valid` are false there. Their observer could not form one digest from ranks that each hold only their own expert rows. The version lag is 0, and their token counts do not use the digest.
- **`checker_accepted` is false.** The checker needs at least 3 updates; this run has 1.
- **Trainer readback.** `complete` and `fallback_free` are false. It lists no fallbacks. The strict MLA block runs the DSA top-k without counting it, and pipeline stages before the last hold no lm_head or logp.
- **Gradient norm.** See `tables/grad-norm.md`. In this run it is 16 to 20 times the native value. The build had two gradient errors, both fixed in `f26c89b5a`; `tables/gradient-fix.md` has the values after the fixes and the rounding test for the rest. The run is not repeated with the fixes.

## Redactions

Run IDs are replaced by `row53-b200-native`, `row53-b200-strict` and `row53-b200-strict-v4`.
