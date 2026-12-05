# INK-56 results on H100, 12-05 (branch `handoff/h100-ink56-strict-results-20261205`)

Run 2026-12-05 07:06-07:19 CET on node-a of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image, one
image step holding node-a's 4 GPUs (no `--overlap`), each stage pinned to one GPU, nothing else on that GPU:
card 0 WS1 v3; cards 1-3 strict-model v3 (P0 card 1; then P1 card 1, P2 v1 card 2, P2 v2 -> P2 v3 card 3; then P3 v1-v3
card 1, `scripts/in_step.sh`). `TRITON_PTXAS_PATH` / `TRITON_PTXAS_BLACKWELL_PATH` set nowhere. TAG r2 for both.

## strict-model v3 (handoff `handoff/h100-ink56-strict-model-20261205` `3dfba9344`)

Versions (`P0/env.txt`): `3.12.16 2.14.1+cu130 13.0 3.8.0 0.8.0 NVIDIA H100 (9, 0)`. P0: `checkpoint.diff` empty (checkpoint identical).
P1: pytest ARITH=v1 rc=0; pytest ARITH=v2 rc=0; pytest ARITH=v3 rc=0. Determinism: `2 passed, 19 deselected in 20.11s`.

| P2 | Gate | Timing (s) | Peak GiB |
|---|---|---|---|
| v1 | 14 PASS, 0 FAIL, ALL_PASS | {'forward_full_s': 2.6776250280090608, 'forward_full_tokens': 300, 'forward_full_packed8_s': 4.771011729026213, 'prefill_256_s': 2.5185749450174626, 'decode_step_s': 0.5435764389985707, 'decode_step_batch8_s': 1.2557476070069242} | 51.05595111846924 |
| v2 | 14 PASS, 0 FAIL, ALL_PASS | {'forward_full_s': 0.6320509070064873, 'forward_full_tokens': 300, 'forward_full_packed8_s': 0.6684502360003535, 'prefill_256_s': 0.5203878900210839, 'decode_step_s': 0.24674275500001386, 'decode_step_batch8_s': 0.2674526600167155} | 50.0762243270874 |
| v3 | 14 PASS, 0 FAIL, ALL_PASS | {'forward_full_s': 0.18232532701222226, 'forward_full_tokens': 300, 'forward_full_packed8_s': 0.19311270699836314, 'prefill_256_s': 0.2059537650202401, 'decode_step_s': 0.1996779410110321, 'decode_step_batch8_s': 0.2199280170025304} | 49.82206439971924 |

P3 (information only):

| arith | tokens | logprob bits equal | visit hashes differing | route_visits_differing | first_partial_visit_differing |
|---|---|---|---|---|---|
| v1 | 300 | 79 | 47 | 47 visits (1-47) | 1 |
| v2 | 300 | 78 | 48 | 47 visits (1-47) | 0 |
| v3 | 300 | 90 | 48 | 47 visits (1-47) | 0 |

v3 had not run on SM90 before; all stages green. Times (CET): P0 07:06-07:08, P1 07:08-07:19, P2 v1 07:08-07:16, P2 v2
07:08-07:12, P2 v3 07:12-07:17, P3 v1-v3 07:19.

## WS1 v3 rerun (handoff `280f087f9`, code `28741eca8`, tree `5b349e5ed...`), folders `ink56-ws1-v3-*`

Card 0, 07:06-07:10 CET. W0 PASS 8 s (code SHA / tree as expected, torch 2.14.1+cu130, Triton 3.8.0); W1 PASS 73 s (three
runs `36 passed`, existing tests `18 passed, 4 skipped`); W2 PASS 71 s; W3 PASS 44 s (`ink56-ws1-v3-W3/bench.md`).
```
two_processes_identical True
same_device_checks 28 failed []
informational_same_bits_as_b200 ink06_embedding 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink10_short_conv_c1024 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink10_short_conv_c2304 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink16_dynamic_kv_conv 2/3 ['coef_sha256', 'fwd_sha256']
informational_same_bits_as_b200 ink17_o_residual 2/2 ['fwd_sha256', 'grad_sha256']
informational_same_bits_as_b200 ink32_lm_head_logprob 1/2 ['fwd_sha256']
informational_same_bits_as_b200 ink32_lm_head_tc_v2 0/3 []
informational_same_bits_as_b200 ink40_vocab_logprob 0/2 []
VERDICT PASS
```
The 12-04 WS1 round (`2b330492d`) is on the 20261204 branch, unchanged.
