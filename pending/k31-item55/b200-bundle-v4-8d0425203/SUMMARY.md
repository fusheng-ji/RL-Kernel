# #995 full bundle, B200, 4 layers, 1 x 8 B200 (TP8 = EP8), score_centering, 11 rollouts (10 updates), strict v4

Code: 8d0425203 = k31/item55-bundle-984 c37159455 (public as fork
branch k31/row53-run-build) + k31/strict-all-seams 3ea7185b3 (strict arithmetic v4, grouped strict experts).
Public since 2026-12-18 as fork branch k31/row57-run-build (8d0425203).
Row 54's multi-update observer recorded token captures in both arms; captures stay local (row54/ step-*.jsonl).
Raw memory samples are stored gzip -9 -n (strict: 151 MB plain, 531k samples at 0.1 s).

| gate | result |
|---|---|
| both arms exit 0 | yes (native 2349 s, strict 53620 s; one job, 15:35:41 of 18 h, no requeue) |
| strict seams (SGLang, 8 ranks) | 14 bound (situ_glu, attn_res, kda, dsa_topk, rmsnorm, logp, kda_conv, kda_norm, gemm, tp_reduce, mla, moe, lm_head, router_top16), 0 native calls, 0 fallbacks, 0 pending |
| strict readback `complete` | false on every rank, from ledger accounting only: `dsa_topk: never dispatched`, `rmsnorm: 1624332 strict calls < 14 x 135361 forwards` (the v4 MLA seam calls strict rmsnorm / DSA top-k directly without bumping the ledger; a ledger fix exists but is not in this build) |
| strict seams (trainer, 8 ranks) | 13 bound, 0 fallbacks; rmsnorm runs the canonical profile by design; entropy unbound (metric only) |
| #992 comparison | comparison-check.v1, conditions_match true, b200-reduced-fixture-scope-substituted |
| row 54 updates | 10/10 valid, version lag 0, adapter lag 0, every rollout on the trainer policy (both arms) |
| row 54 tokens, strict v4 | **0 / 2,116,782 mismatched**, mean abs diff 0.0 on every step, pass **true** |
| row 54 tokens, native | 2,113,963 / 2,114,036 mismatched, median mean abs diff 0.0126, pass false |
| sparse attention exercised | 684 of 704 strict responses reach >= 2,048 tokens; index_topk = 2048 |
| #994 perf report (steps 1-10 medians) | strict/native step 37.0x, rollout 78.3x, train 10.6x, logp 8.9x, sync 0.99x; peak HBM 59.4 vs 44.9 GiB per rank; host 384 vs 362 GiB |
| #995 create | **accepted**: kimi-k31.cuda-bundle.v1, 48 artifacts, verify passes |
| #995 create-probe + verify | 48 artifacts, verified |
| leak scan (decompressed copy, job id) | 0 hits |

Perf caveat: the strict arm runs SGLang without CUDA graphs (v4 tp_reduce runs eagerly, `--sglang-disable-cuda-graph`);
native decodes with CUDA graphs. v4's strict MoE (grouped, per adapter/expert) and MLA (re-expands KV per request)
are correctness paths, not optimized.
