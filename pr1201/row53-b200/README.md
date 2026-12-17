# RFC #924 row 53: B200 full-checkpoint controlled comparison (PR #1201)

One native arm and one RL-Kernel strict arm (strict arithmetic v3) of Miles' Kimi-K3.1 W4A16 LoRA recipe, run on the released 93-layer checkpoint on 4 × 8 B200 with TP4 PP4 CP1 EP8 (DP2) and a TP32 EP32 attention-DP4 rollout, for 2 steps per arm.

| File | Content |
|---|---|
| `native-run.json`, `strict-run.json` | `kimi-k31.comparison-run.v1` manifests: match block, checkpoint verification, strict provenance |
| `native-perf.jsonl`, `strict-perf.jsonl` | `kimi-k31.perf-step.v1`: one record per step (phase times, tokens, peak HBM per rank, peak host memory per node) |
| `*-perf.jsonl.meta.json` | `kimi-k31.perf-steps-meta.v1`: phase definitions and sampling methods |
| `comparison.json` | `kimi-k31.comparison-check.v1` from `tools/validation/kimi_k31_comparison_b200.py`, regenerated from the two manifests in this folder |

Reproduce the check from a checkout of the PR head:

```
python -m tools.validation.kimi_k31_comparison_b200 --native native-run.json --strict strict-run.json --out comparison.json
```

## Build revision

`rlk_revision` in both manifests (`c6d6360fd569f1a56f661839f4cd86d48d764021`) is the revision that ran. It is an integration build, not the PR head, published on the fork branch `k31/row53-run-build` (https://github.com/fusheng-ji/RL-Kernel/tree/k31/row53-run-build). #992's checker requires a 40-hex revision and equal revisions across the two arms, so the field is kept as recorded.

- **Identical to the PR head:** the 8 non-test files that PR #1201 changes.
- **Extra code in the build:** the row 54 multi-update observer (#1062) and the row 55 bundle's strict-arithmetic v4 work in progress. These are 32 files absent from the PR head and 17 others that differ, including strict runtime modules.
- **Selection:** the strict arm selected arithmetic v3, not v4.

## Redactions

The run IDs are replaced by `row53-b200-native` and `row53-b200-strict` (the originals contained scheduler job identifiers), in every file including `comparison.json`. No other field was changed.
