# INK-56 results on H100, 12-04/05 (shared branch `handoff/h100-ink56-strict-results-20261204`)

| Folder | Part | Handoff / code | Summary |
|---|---|---|---|
| `P0` ... `P3-v2` | strict-model | `76e34d98e` / `22e79b61e` | this file (below) |
| `ink56-ws1-*` | WS1 kernels | `2b330492d` / `e4071369d` | `ink56-ws1-SUMMARY.md` |
| `moe-M0` ... `moe-M3` | moe-kernels | `da765fdce` | `moe-SUMMARY.md` |
| `ink56-abl-*` | ablations-seq | `4f1973d0c` / `7e370d714` | `ink56-abl-SUMMARY.md` |
| `ink56-ops-K0` ... `K6` | ops-kernels round 2 | `8b540eaa3` / `b9af22851` | `ink56-ops-SUMMARY.md` |
| `ink56-ops-round1-8b851de73/` | ops-kernels round 1 | `06ef367db` / `8b851de73` | its `SUMMARY.md` |
| `AK0` ... `AK4` | attention kernel | `659b4842f` / `ffc840b29` | `AK-SUMMARY.md` |
| `ink56-sglang/` | SGLang binding v1 | S0/S1 `76337b693`, S2-S7 `c75ebf46f` / `6fd194038` | `ink56-sglang/SUMMARY.md` |
| `miles-binding/` | Miles binding | `bc351bbec` | `miles-binding/SUMMARY.md`; M2 not green: `../not-green-attempts/m2_ep8-r1/` |
| `AK0-r2` ... `AK4-r2` | attention kernel round 2 | `7ad1c8a03` | `AK-SUMMARY.md` (round 2) |
| `miles-binding/M2p`, `M0-v3`, `M1-v3` | Miles binding v3 | `dc76a823f` | `miles-binding/SUMMARY.md` (v3 revision) |
| `moe-M0-r2` ... `moe-M3-r2` | moe-kernels r2 | `6f06ca732` | `moe-SUMMARY.md` (revision r2) |
| `ink56-ws2-W0`, `ink56-ws2-W1` | WS2 | `fa310908a` | `ink56-ws2-SUMMARY.md`; W3: H100 TP1 green, TP2/TP4 B200-only (topology): `../not-green-attempts/ink56-ws2-W3-r1/` |

## strict-model (handoff `76e34d98e`, tested code `22e79b61e`), TAG r1

Run 2026-12-04/05 on node-a / node-b of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image (`miles-inkling2-mini.sqsh`, H0 digest `sha256:0a106222...`), one Miles-image step per node holding its 4 GPUs (no `--overlap`), each stage pinned to one GPU of that step, nothing else on that GPU. node-a, 12-05 03:37-03:47 CET: P0 card 1; then P1 card 1, P2 v1 card 2, P2 v2 card 3 in parallel; then P3 v1, v2
card 1 (`scripts/in_step.sh`, way A).

Versions (`P0/env.txt`): `3.12.16 2.14.1+cu130 13.0 3.8.0 0.8.0 NVIDIA H100 (9, 0)`. P0: `checkpoint.diff` empty (checkpoint identical).

P1: pytest ARITH=v1 rc=0; pytest ARITH=v2 rc=0 (each `14 passed, 1 deselected`). Determinism: `.                                                                        [100%] / 1 passed, 14 deselected in 18.94s`.

| P2 | Gate | Timing (s) | Peak GiB |
|---|---|---|---|
| v1 | 14 PASS, 0 FAIL, ALL_PASS | {'forward_full_s': 2.6427039480186068, 'forward_full_tokens': 300, 'forward_full_packed8_s': 4.672000445018057, 'prefill_256_s': 2.5802309040154796, 'decode_step_s': 0.5494156540080439, 'decode_step_batch8_s': 1.2671185979852453} | 51.05595111846924 |
| v2 | 14 PASS, 0 FAIL, ALL_PASS | {'forward_full_s': 0.6286058730038349, 'forward_full_tokens': 300, 'forward_full_packed8_s': 0.6573728459770791, 'prefill_256_s': 0.5381979229860008, 'decode_step_s': 0.26032284399843775, 'decode_step_batch8_s': 0.2809922950109467} | 50.0772180557251 |

P3 (information only):

| arith | tokens | logprob bits equal | visit hashes differing | route_visits_differing | first_partial_visit_differing |
|---|---|---|---|---|---|
| v1 | 300 | 79 | 47 | 47 visits (1-47) | 1 |
| v2 | 300 | 78 | 48 | 47 visits (1-47) | 0 |
