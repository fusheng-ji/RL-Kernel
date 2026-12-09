# Qwen3-Next ablation baseline B on 1 x 4 H100

Handoff `607ddcfbb`, `<SRC>` = `d1aa7ccf0`. node-b of `<JOB_7>`, one node step holding its 4 GPUs; `run.sh` with
`CAP_HOURS=9.5`, rows in the order A1 A6 A11 A9 A2 A7 A4 A3 A5 A8a A8b A10 A4b, outputs on node-local disk and copied
back afterwards. Started 2026-12-08 19:36 CET, `run.sh` exit 0 at 2026-12-09 04:47 CET. Times CET.

## Steps

| Step | rc | min | | Step | rc | min |
|---|---:|---:|---|---|---:|---:|
| build | 0 | 2 | | chain | 0 | 87 |
| gsm8k-A0 | 0 | 15 | | gsm8k-report | 0 | 0 |
| l2-A1 | 0 | 17 | | gsm8k-A1 | 0 | 13 |
| l2-A6 | 0 | 17 | | gsm8k-A6 | 0 | 13 |
| l2-A11 | 0 | 27 | | gsm8k-A11 | 0 | 10 |
| l2-A9 | 0 | 27 | | gsm8k-A9 | 0 | 13 |
| l2-A2 | 0 | 26 | | gsm8k-A2 | 0 | 12 |
| l2-A7 | 0 | 27 | | gsm8k-A7 | 0 | 10 |
| l2-A4 | 0 | 27 | | gsm8k-A4 | 0 | 12 |
| l2-A3 | 0 | 27 | | gsm8k-A3 | 0 | 13 |
| l2-A5 | 0 | 27 | | gsm8k-A5 | 0 | 12 |
| l2-A8a | 0 | 27 | | gsm8k-A8a | 0 | 13 |
| l2-A8b | 0 | 27 | | gsm8k-A8b | 0 | 13 |
| l2-A10 | 0 | 27 | | gsm8k-A10 | 0 | 13 |
| l2-A4b | 0 | 31 (A4b run) | | gsm8k-A4b | 0 | 13 (A4b run) |

Gates: `gsm8k-A0` rc 0 and A0 `bitwise_equal_fraction` 1.0; every `l2-<row>` rc 0 with `l2_matrix_status`, `summary`
(`cells`, `cells_logprobs_bitwise_equal`, `first_drift`), `row` and `source_commit` `d1aa7ccf…`; every `gsm8k-<row>`
rc 0 with both worker files; no "CUDA driver error: file not found" in `C/gsm8k/logs/` or `C/rows/*.log`. A4b was not
started in the first run (the 9.5 h cap was reached after A10); it ran in a second run (below), all gates as above.

## Results (H100 next to B200)

l2 cells: raw-bit equal over all outputs / 16 (logprobs bitwise equal in the same count for every row). GSM8K: rollout vs
replay, 64 sequences, 20,604 tokens.

| Row | Strict component replaced | B200 l2 | H100 l2 | B200 first drift | H100 first drift | B200 tokens bitwise | H100 tokens bitwise | B200 p99 \|Δ logprob\| | H100 p99 \|Δ logprob\| |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| A0 | none | 16/16 | – (gsm8k only) | – | – | 100% | 100% | 0 | 0 |
| A1 | `VLLM_BATCH_INVARIANT` off | 16/16 | 16/16 | none | none | 100% | 100% | 0 | 0 |
| A2 | dense GEMM (incl. LM head, router) | 0/16 | 0/16 | L0 GDN mixer | L0 MoE mlp | 63.8% | 62.9% | 0.171 | 0.189 |
| A3 | TP all-reduce | 0/16 | 0/16 | L0 GDN mixer | L0 GDN mixer | 62.7% | 62.7% | 0.194 | 0.194 |
| A4 | GDN conv + recurrence | 0/16 | 0/16 | L0 GDN mixer | L0 GDN mixer | 62.6% | 62.4% | 0.189 | 0.189 |
| A4b | GDN conv | 0/16 | 0/16 | L0 GDN mixer | L0 GDN mixer | 62.6% | 62.6% | 0.194 | 0.194 |
| A5 | MoE routing + combine | 0/16 | 0/16 | L0 MoE | L0 MoE mlp | 62.9% | 62.9% | 0.182 | 0.182 |
| A6 | MoE grouped GEMM | 16/16 | 16/16 | none | none | 100% | 100% | 0 | 0 |
| A7 | attention core | 0/16 | 0/16 | L3 attention | L3 full_attention mixer | 62.9% | 63.1% | 0.189 | 0.187 |
| A8a | zero-centred RMSNorm | 0/16 | 0/16 | L0 post-attention norm | L0 post_attention_layernorm | 91.1% | 91.1% | 0.083 | 0.083 |
| A8b | gated RMSNorm | 0/16 | 0/16 | L0 GDN mixer | L0 GDN mixer | 62.6% | 62.7% | 0.180 | 0.179 |
| A9 | vocab-parallel logprob | 0/16 | 0/16 | logprob only | logprob only (`lm_head_logprob`) | 81.9% | 81.9% | 2e-7 | 2.4e-7 |
| A10 | RoPE | 0/16 | 0/16 | L3 attention | L3 full_attention mixer | 62.6% | 62.6% | 0.190 | 0.190 |
| A11 | all of the above | 0/16 | 0/16 | L0 GDN mixer | L0 GDN mixer | 50.6% | 50.4% | 0.183 | 0.194 |

Difference to B200 in the first drift: A2 (dense GEMM) first drifts at L0 MoE `mlp` on H100, at L0 GDN mixer on B200.

Not included (README): tensor files, `first-divergence/`, `rollout/`, `recompute/`, `rendezvous` files; also left out
(not in the README's list): `C/rows/<row>/matrix/gpu-probe.*` and `provider-binary.json`.

## A4b (second run, 2026-12-09)

Same node, same node-local `<OUT>` (the first run's outputs kept there), same checkout and environment; README's one
command again with `CAP_HOURS=3`. `run.sh` resumed: it skipped every finished step and ran only `l2-A4b`, `gsm8k-A4b`
and `gsm8k-report` (16:18-17:02 CET, `run.sh exit=0`, `ALL_DONE`; its log is `run-a4b.log`). `steps.txt`, `C/gsm8k.log`
and `C/gsm8k/report.json` are the rewritten files: `steps.txt` keeps the first run's lines and appends the second
run's; `report.json` now covers A0-A11 and A4b, and every other row's result in it is unchanged from the first report.

- `l2-A4b` rc 0 (31 min): `l2_matrix_status` "failed", `summary` 16 cells, 0 logprobs bitwise equal, first drift
  layer 0 GDN `mixer` (case `p0008-b1-chunked`), `row` A4b, `source_commit` `d1aa7ccf0`.
- `gsm8k-A4b` rc 0 (13 min): both worker files; 20,604 tokens, 62.6% bitwise, p99 |Δ logprob| 0.194, max 0.859.
- No "CUDA driver error: file not found" in the new logs.

Notes:
- The "SKIP l2-A4b (cap)" / "SKIP gsm8k-A4b (cap)" entries in our scheduler's one-line summary of the second run came
  from the first run's lines that `steps.txt` carries over (the resume keeps them); `steps.txt` itself shows the second
  run's `START` / `END ... rc=0` for both steps.
- About 10 s after the second run ended, a second call of our A4b launcher was stopped by its own guard ("out-a4b
  exists") before starting anything; no step ran and no file changed.
