# INK-56 Miles binding: H100 evidence (`h100-v3m/`)

Code: RL-Kernel `5590b5339` (H100 handoff; its `rl_engine/` and `tests/` trees equal the binding PR head `ab5314692`:
`rl_engine` `89ee3457...`, `tests` `bef248e3...`). Miles image: torch 2.14.1+cu130, Triton 3.8.0, Miles `1e1d3fe8`. 2026-12-09.

| Folder | Run | Result |
| --- | --- | --- |
| `M0/` | 1×H100 preflight: identity, seam, CPU + GPU tests | identity as expected, `ptxas_env []`, seam roots from the binding package, `65 passed` |
| `M1/` | 1×H100 binding check vs `forward_full` (tiny model + real weights, `ARITH` v1/v2/v3) | 0 bit mismatches: tiny 0 / 192 tokens (finite grads), real 0 / 2×4,308 per `ARITH`; op ids in `real_v*.json` |
| `M2/` | 2×4 H100, Miles TorchTitan FSDP2 + EP8, `ARITH=v3`, unchanged `run_inkling2_mini.py` | `gates.json`: `all_gates True` (passthrough = native on 720,971 tokens; 32 forwards ranks 0-7, 48 visits, `fallback_free`; parity 0 / 46,592; `contract_ok`) |

`M2/bound16/readback/`, `M2/bound_real/readback/`: per-rank strict readback (first forward as `*-first.json`, every forward in `*.jsonl`).
`cmp_native_pass.json`: passthrough vs native. `cmp_native16_bound16.json`: strict vs native, informational (strict differs from native by design).
`parity_bound16.json`: trainer `old_log_probs` vs `forward_full`.
Train logs, Ray logs and `.pt` dumps are left out. Paths are shown as `<WORK>`, PCI ids as `<PCI>`.
